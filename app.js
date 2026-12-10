import { SlorpInferenceEngine } from "./inference.js";

const DEFAULT_MODEL_URL = "./model/third_option_model.safetensors";

const PRESETS = [
  ["cold", "hot"],
  ["pord", "hot"],
  ["awake", "asleep"],
  ["gwipping", "asleep"],
  ["sun", "moon"],
  ["bonk", "sun"],
  ["accept", "decline"],
  ["sicnorp", "accept"],
];

const FALLBACK_TRIPLETS = [
  ["hot", "pord", "cold"],
  ["awake", "gwipping", "asleep"],
  ["sun", "bonk", "moon"],
  ["accept", "sicnorp", "decline"],
];

const el = {
  statusPill: document.getElementById("status-pill"),
  statusText: document.getElementById("status-text"),
  fileInput: document.getElementById("model-file"),
  inputA: document.getElementById("input-a"),
  inputB: document.getElementById("input-b"),
  swapBtn: document.getElementById("swap-btn"),
  runBtn: document.getElementById("run-btn"),
  presets: document.getElementById("presets"),
  topWord: document.getElementById("top-word"),
  topConf: document.getElementById("top-conf"),
  inventedWord: document.getElementById("invented-word"),
  probList: document.getElementById("prob-list"),
  noticeBox: document.getElementById("notice-box"),
  tripletsBox: document.getElementById("triplets-box"),
  metricsBox: document.getElementById("metrics-box"),
  dsBox: document.getElementById("ds-box"),
};

let engine = null;

function setStatus(state, text) {
  el.statusPill.className = `status-pill ${state}`;
  el.statusText.textContent = text;
}

function renderTriplets(triplets) {
  el.tripletsBox.innerHTML = "";
  for (const t of triplets) {
    const row = document.createElement("div");
    row.className = "triplet-item";
    row.innerHTML = `
      <span>${t[0]} &harr; ${t[2]}</span>
      <span class="pord-tag">${t[1]}</span>
    `;
    el.tripletsBox.appendChild(row);
  }
}

function renderMetrics(metrics) {
  if (!metrics || !metrics.experiment) {
    el.metricsBox.innerHTML = `<div class="lbl">Load a Colab-trained .safetensors model to view metrics.</div>`;
    return;
  }
  const tiles = [
    ["Parameters", Number(metrics.num_params || 0).toLocaleString()],
    ["Final Loss", metrics.final_loss ?? "-"],
    ["Word Accuracy", `${((metrics.word_accuracy || 0) * 100).toFixed(1)}%`],
    ["Char Seq Acc", `${((metrics.char_sequence_accuracy || 0) * 100).toFixed(1)}%`],
  ];
  el.metricsBox.innerHTML = tiles
    .map(
      ([label, val]) => `
      <div class="metric-tile">
        <div class="lbl">${label}</div>
        <div class="val">${val}</div>
      </div>`
    )
    .join("");
}

function renderDsSummary(dsSummary) {
  const signals = dsSummary?.top_word_signals || [];
  if (!signals.length) {
    el.dsBox.innerHTML = `<div class="lbl">Data science correlation signals appear after Colab training.</div>`;
    return;
  }
  el.dsBox.innerHTML = signals
    .map(
      ([feat, corr]) => `
      <div class="triplet-item">
        <span>${feat}</span>
        <span class="pord-tag">r = ${Number(corr).toFixed(3)}</span>
      </div>`
    )
    .join("");
}

function runPrediction() {
  if (!engine) return;
  const a = el.inputA.value.trim();
  const b = el.inputB.value.trim();
  if (!a || !b) return;

  const out = engine.predict(a, b);
  el.topWord.textContent = out.topWord || "-";
  el.topConf.textContent = `${(out.topConfidence * 100).toFixed(1)}% confidence`;
  el.inventedWord.textContent = out.inventedWord || "-";

  el.probList.innerHTML = out.rankedWords
    .slice(0, 5)
    .map(
      (item) => `
      <div class="prob-row">
        <span>${item.word}</span>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${(item.prob * 100).toFixed(1)}%"></div>
        </div>
        <span>${(item.prob * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

function loadModelBuffer(buffer, label) {
  engine = new SlorpInferenceEngine(buffer);
  setStatus("ready", `Model ready (${label})`);
  el.runBtn.disabled = false;
  el.noticeBox.hidden = true;
  renderTriplets(engine.triplets?.length ? engine.triplets : FALLBACK_TRIPLETS);
  renderMetrics(engine.metrics);
  renderDsSummary(engine.dsSummary);
  runPrediction();
}

async function init() {
  renderTriplets(FALLBACK_TRIPLETS);
  renderMetrics(null);
  renderDsSummary(null);

  for (const [a, b] of PRESETS) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "preset-chip";
    chip.textContent = `slorp(${a}, ${b})`;
    chip.addEventListener("click", () => {
      el.inputA.value = a;
      el.inputB.value = b;
      runPrediction();
    });
    el.presets.appendChild(chip);
  }

  el.swapBtn.addEventListener("click", () => {
    const tmp = el.inputA.value;
    el.inputA.value = el.inputB.value;
    el.inputB.value = tmp;
    runPrediction();
  });

  el.runBtn.addEventListener("click", runPrediction);
  el.inputA.addEventListener("keydown", (e) => e.key === "Enter" && runPrediction());
  el.inputB.addEventListener("keydown", (e) => e.key === "Enter" && runPrediction());

  el.fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      loadModelBuffer(buf, file.name);
    } catch (err) {
      setStatus("error", `Failed to load ${file.name}`);
      el.noticeBox.hidden = false;
      el.noticeBox.textContent = err.message;
    }
  });

  try {
    const res = await fetch(DEFAULT_MODEL_URL);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const buf = await res.arrayBuffer();
    loadModelBuffer(buf, "third_option_model.safetensors");
  } catch (err) {
    setStatus("error", "Awaiting Colab .safetensors");
    el.runBtn.disabled = true;
    el.noticeBox.hidden = false;
    el.noticeBox.textContent =
      "Model weights not found at ./model/third_option_model.safetensors yet. Run scripts/colab_train.py on Google Colab or load a local .safetensors file above.";
  }
}

init();
