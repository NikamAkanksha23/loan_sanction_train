import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svm.pkl")

# ---------------------------------------------------------------------------
# Load the model once at startup
# ---------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# The model describes its own inputs, so the form builds itself.
N_FEATURES = int(getattr(model, "n_features_in_", 0) or 0)
FEATURE_NAMES = getattr(model, "feature_names_in_", None)
if FEATURE_NAMES is not None:
    FEATURE_NAMES = [str(n) for n in FEATURE_NAMES]
    N_FEATURES = len(FEATURE_NAMES)
if not N_FEATURES:
    raise RuntimeError(
        "Could not detect the number of input features from svm.pkl. "
        "Set N_FEATURES (and optionally FEATURE_NAMES) manually in app.py."
    )
if FEATURE_NAMES is None:
    FEATURE_NAMES = [f"Feature {i + 1}" for i in range(N_FEATURES)]

CLASSES = [str(c) for c in getattr(model, "classes_", [])]

# Optional: map raw class labels to friendly names, e.g. {"0": "Benign", "1": "Malignant"}
CLASS_LABELS = {}


def label_for(raw):
    return CLASS_LABELS.get(str(raw), str(raw))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SVM Classifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #e9eef3;
      --panel: #12303a;
      --panel-text: #e6f1f0;
      --panel-muted: #9fbcbc;
      --card: #ffffff;
      --ink: #14262c;
      --muted: #5d7077;
      --line: #d5dee3;
      --accent: #0f8f83;
      --accent-dark: #0b6f66;
      --warm: #f2b441;
      --error: #b3261e;
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; }
    body {
      font-family: "Sora", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
      line-height: 1.55;
    }
    .shell {
      display: grid;
      grid-template-columns: minmax(280px, 380px) 1fr;
      min-height: 100vh;
    }

    /* Left panel */
    .side {
      background: var(--panel);
      color: var(--panel-text);
      padding: 56px 40px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 40px;
    }
    .side h1 { font-size: 2rem; line-height: 1.15; margin: 0 0 16px; font-weight: 700; letter-spacing: -0.02em; }
    .side p { color: var(--panel-muted); margin: 0 0 12px; max-width: 34ch; font-size: .95rem; }
    .facts { display: grid; gap: 14px; margin: 0; padding: 0; list-style: none; }
    .facts li { display: flex; justify-content: space-between; gap: 16px; border-top: 1px solid rgba(255,255,255,.14); padding-top: 12px; font-size: .9rem; }
    .facts span:first-child { color: var(--panel-muted); }
    .facts span:last-child { font-weight: 600; text-align: right; }

    /* Right: form */
    .main { padding: 56px clamp(24px, 5vw, 72px); display: flex; align-items: flex-start; justify-content: center; }
    .card {
      width: 100%; max-width: 760px;
      background: var(--card);
      border-radius: var(--radius);
      box-shadow: 0 18px 50px -24px rgba(18, 48, 58, .35);
      padding: 36px;
    }
    .card h2 { margin: 0 0 4px; font-size: 1.3rem; }
    .card .sub { margin: 0 0 24px; color: var(--muted); font-size: .92rem; }

    .tabs { display: inline-flex; background: var(--bg); border-radius: 10px; padding: 4px; margin-bottom: 22px; }
    .tabs button {
      border: 0; background: transparent; color: var(--muted);
      font: inherit; font-size: .88rem; font-weight: 500;
      padding: 8px 16px; border-radius: 8px; cursor: pointer;
    }
    .tabs button[aria-selected="true"] { background: #fff; color: var(--ink); box-shadow: 0 1px 3px rgba(0,0,0,.12); }

    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 16px; }
    label { display: block; font-size: .82rem; font-weight: 500; color: var(--muted); margin-bottom: 6px; overflow-wrap: anywhere; }
    input[type="number"], textarea {
      width: 100%; font: inherit; color: var(--ink);
      border: 1.5px solid var(--line); border-radius: 10px;
      padding: 11px 12px; background: #fff;
      transition: border-color .15s, box-shadow .15s;
    }
    textarea { min-height: 120px; resize: vertical; }
    input:focus, textarea:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 4px rgba(15,143,131,.15); }

    .actions { display: flex; gap: 12px; margin-top: 26px; flex-wrap: wrap; }
    .btn {
      font: inherit; font-weight: 600; font-size: .95rem;
      border-radius: 10px; padding: 13px 26px; cursor: pointer; border: 1.5px solid transparent;
    }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-primary:hover { background: var(--accent-dark); }
    .btn-primary:disabled { opacity: .6; cursor: progress; }
    .btn-ghost { background: transparent; border-color: var(--line); color: var(--muted); }
    .btn-ghost:hover { border-color: var(--muted); color: var(--ink); }
    .btn:focus-visible, .tabs button:focus-visible { outline: 3px solid var(--warm); outline-offset: 2px; }

    .hint { font-size: .82rem; color: var(--muted); margin: 8px 0 0; }

    /* Result */
    .result { margin-top: 30px; border-radius: var(--radius); padding: 24px; background: var(--panel); color: var(--panel-text); display: none; }
    .result.show { display: block; animation: pop .25s ease-out; }
    .result .k { color: var(--panel-muted); font-size: .85rem; margin: 0 0 4px; }
    .result .v { font-size: 2.1rem; font-weight: 700; margin: 0; letter-spacing: -0.02em; }
    .result.err { background: #fdecea; color: var(--error); }
    .result.err .k { color: var(--error); }
    .result.err .v { font-size: 1.05rem; font-weight: 600; }
    .bars { margin-top: 18px; display: grid; gap: 10px; }
    .bar-row { display: grid; grid-template-columns: minmax(70px, 140px) 1fr 52px; gap: 12px; align-items: center; font-size: .85rem; }
    .track { height: 8px; background: rgba(255,255,255,.15); border-radius: 99px; overflow: hidden; }
    .fill { height: 100%; background: var(--warm); border-radius: 99px; transition: width .5s ease; }
    .bar-row span:last-child { text-align: right; font-variant-numeric: tabular-nums; }

    @keyframes pop { from { transform: translateY(6px); opacity: 0; } to { transform: none; opacity: 1; } }
    @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

    @media (max-width: 860px) {
      .shell { grid-template-columns: 1fr; }
      .side { padding: 36px 24px; gap: 24px; }
      .main { padding: 24px 16px 48px; }
      .card { padding: 24px 18px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="side">
      <div>
        <h1>SVM classifier</h1>
        <p>Enter values for each feature and get the model's prediction instantly.</p>
      </div>
      <ul class="facts">
        <li><span>Model</span><span>{{ model_name }}</span></li>
        <li><span>Inputs</span><span>{{ n_features }} features</span></li>
        {% if classes %}<li><span>Classes</span><span>{{ classes|join(", ") }}</span></li>{% endif %}
      </ul>
    </aside>

    <main class="main">
      <section class="card">
        <h2>Make a prediction</h2>
        <p class="sub">Fill in every field, then select Predict.</p>

        <div class="tabs" role="tablist">
          <button role="tab" id="tab-fields" aria-selected="true" aria-controls="pane-fields">Fill fields</button>
          <button role="tab" id="tab-paste" aria-selected="false" aria-controls="pane-paste">Paste values</button>
        </div>

        <form id="form" novalidate>
          <div id="pane-fields" class="grid" role="tabpanel" aria-labelledby="tab-fields">
            {% for name in features %}
            <div>
              <label for="f{{ loop.index0 }}">{{ name }}</label>
              <input type="number" step="any" id="f{{ loop.index0 }}" name="f{{ loop.index0 }}" inputmode="decimal" required>
            </div>
            {% endfor %}
          </div>

          <div id="pane-paste" role="tabpanel" aria-labelledby="tab-paste" hidden>
            <label for="paste">{{ n_features }} numbers separated by commas or spaces</label>
            <textarea id="paste" placeholder="5.1, 3.5, 1.4, 0.2"></textarea>
            <p class="hint">Order: {{ features|join(", ") }}</p>
          </div>

          <div class="actions">
            <button type="submit" class="btn btn-primary" id="submit">Predict</button>
            <button type="button" class="btn btn-ghost" id="reset">Clear</button>
          </div>
        </form>

        <div id="result" class="result" role="status" aria-live="polite"></div>
      </section>
    </main>
  </div>

  <script>
    const N = {{ n_features }};
    const form = document.getElementById("form");
    const resultBox = document.getElementById("result");
    const submitBtn = document.getElementById("submit");
    const tabFields = document.getElementById("tab-fields");
    const tabPaste = document.getElementById("tab-paste");
    const paneFields = document.getElementById("pane-fields");
    const panePaste = document.getElementById("pane-paste");

    function showTab(which) {
      const fields = which === "fields";
      tabFields.setAttribute("aria-selected", fields);
      tabPaste.setAttribute("aria-selected", !fields);
      paneFields.hidden = !fields;
      panePaste.hidden = fields;
    }
    tabFields.onclick = () => showTab("fields");
    tabPaste.onclick = () => showTab("paste");

    function collectValues() {
      if (!panePaste.hidden) {
        const parts = document.getElementById("paste").value.split(/[\\s,;]+/).filter(Boolean);
        return parts.map(Number);
      }
      return Array.from(paneFields.querySelectorAll("input")).map(i => i.value === "" ? NaN : Number(i.value));
    }

    function showError(msg) {
      resultBox.className = "result err show";
      resultBox.innerHTML = '<p class="k">Could not predict</p><p class="v"></p>';
      resultBox.querySelector(".v").textContent = msg;
    }

    function showResult(data) {
      resultBox.className = "result show";
      let html = '<p class="k">Prediction</p><p class="v"></p>';
      if (data.probabilities) {
        html += '<div class="bars">' + data.probabilities.map(p =>
          '<div class="bar-row"><span></span><div class="track"><div class="fill" style="width:' + (p.value * 100).toFixed(1) + '%"></div></div><span>' + (p.value * 100).toFixed(1) + '%</span></div>'
        ).join("") + "</div>";
      }
      resultBox.innerHTML = html;
      resultBox.querySelector(".v").textContent = data.label;
      if (data.probabilities) {
        resultBox.querySelectorAll(".bar-row").forEach((row, i) => {
          row.firstElementChild.textContent = data.probabilities[i].label;
        });
      }
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const values = collectValues();
      if (values.length !== N || values.some(v => Number.isNaN(v))) {
        showError("Enter a number for all " + N + " features.");
        return;
      }
      submitBtn.disabled = true;
      submitBtn.textContent = "Predicting...";
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ values })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Request failed");
        showResult(data);
      } catch (err) {
        showError(err.message);
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Predict";
      }
    });

    document.getElementById("reset").onclick = () => {
      form.reset();
      resultBox.className = "result";
      resultBox.innerHTML = "";
    };
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(
        PAGE,
        features=FEATURE_NAMES,
        n_features=N_FEATURES,
        classes=[label_for(c) for c in CLASSES],
        model_name=type(model).__name__,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    values = payload.get("values")

    if not isinstance(values, list) or len(values) != N_FEATURES:
        return jsonify(error=f"Expected {N_FEATURES} values."), 400
    try:
        x = np.array(values, dtype=float).reshape(1, -1)
    except (TypeError, ValueError):
        return jsonify(error="All values must be numbers."), 400

    try:
        pred = model.predict(x)[0]
        out = {"label": label_for(pred)}

        # Class probabilities only exist if the SVM was trained with probability=True
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(x)[0]
                out["probabilities"] = [
                    {"label": label_for(c), "value": float(p)}
                    for c, p in zip(CLASSES, proba)
                ]
            except Exception:
                pass
        return jsonify(out)
    except Exception as exc:  # surface model errors to the UI
        return jsonify(error=str(exc)), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
