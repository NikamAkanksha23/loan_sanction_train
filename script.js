const form = document.getElementById("form");
const resultBox = document.getElementById("result");
const submitBtn = document.getElementById("submit");
const N = Number(form.dataset.n);

function collectValues() {
  return Array.from(form.querySelectorAll("input, select")).map((el) =>
    el.value === "" ? NaN : Number(el.value)
  );
}

function showError(message) {
  resultBox.className = "result err show";
  resultBox.innerHTML = '<p class="k">Could not predict</p><p class="v"></p>';
  resultBox.querySelector(".v").textContent = message;
}

function showResult(data) {
  resultBox.className = "result show";
  resultBox.innerHTML = '<p class="k">Prediction</p><p class="v"></p>';
  resultBox.querySelector(".v").textContent = data.label;

  if (data.probabilities && data.probabilities.length) {
    const bars = document.createElement("div");
    bars.className = "bars";
    data.probabilities.forEach((p) => {
      const row = document.createElement("div");
      row.className = "bar-row";

      const name = document.createElement("span");
      name.textContent = p.label;

      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = (p.value * 100).toFixed(1) + "%";
      track.appendChild(fill);

      const pct = document.createElement("span");
      pct.textContent = (p.value * 100).toFixed(1) + "%";

      row.append(name, track, pct);
      bars.appendChild(row);
    });
    resultBox.appendChild(bars);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const values = collectValues();
  if (values.length !== N || values.some((v) => Number.isNaN(v))) {
    showError("Fill in all " + N + " fields before predicting.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    });

    let data;
    try {
      data = await response.json();
    } catch (e) {
      throw new Error("Server error (" + response.status + "). Check the Render logs.");
    }

    if (!response.ok) throw new Error(data.error || "Request failed");
    showResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict";
  }
});

document.getElementById("reset").addEventListener("click", () => {
  form.reset();
  resultBox.className = "result";
  resultBox.innerHTML = "";
});
