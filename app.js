import { SlorpInferenceEngine } from "./inference.js";

const DEFAULT_MODEL_URL = "./model/third_option_model.safetensors";

const el = {
  inputA: document.getElementById("input-a"),
  inputB: document.getElementById("input-b"),
  runBtn: document.getElementById("run-btn"),
  resultWord: document.getElementById("result-word"),
  statusText: document.getElementById("status-text"),
  fileInput: document.getElementById("model-file"),
};

let engine = null;

function runPrediction() {
  if (!engine) return;
  const a = el.inputA.value.trim();
  const b = el.inputB.value.trim();
  if (!a || !b) {
    el.resultWord.textContent = "-";
    return;
  }

  const out = engine.predict(a, b, { temperature: 0.85, topK: 8 });
  el.resultWord.textContent = out.inventedWord || "-";
}

function loadBuffer(buffer, label) {
  engine = new SlorpInferenceEngine(buffer);
  el.runBtn.disabled = false;
  el.statusText.textContent = `Ready (${label})`;
  runPrediction();
}

async function init() {
  el.runBtn.addEventListener("click", runPrediction);
  el.inputA.addEventListener("keydown", (e) => e.key === "Enter" && runPrediction());
  el.inputB.addEventListener("keydown", (e) => e.key === "Enter" && runPrediction());

  el.fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      loadBuffer(buf, file.name);
    } catch (err) {
      el.runBtn.disabled = true;
      el.resultWord.textContent = "-";
      el.statusText.textContent = err.message;
    }
  });

  try {
    const res = await fetch(DEFAULT_MODEL_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const buf = await res.arrayBuffer();
    loadBuffer(buf, "CharGRU v3");
  } catch (err) {
    el.runBtn.disabled = true;
    el.resultWord.textContent = "-";
    el.statusText.textContent = `Awaiting v3 model (${err.message})`;
  }
}

init();
