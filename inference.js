/**
 * Dependencyless browser Safetensors parser & autoregressive CharGRU inference engine
 * for SlorpCharGenV2 (Third Option Inventer v2).
 */

const TEXT_DECODER = new TextDecoder("utf-8");

function float16ToFloat32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / Math.pow(2, 10));
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -1 : 1) * Infinity;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / Math.pow(2, 10));
}

export function parseSafetensors(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 8) {
    throw new Error("Invalid safetensors buffer: too short.");
  }

  const view = new DataView(buffer);
  const low = view.getUint32(0, true);
  const high = view.getUint32(4, true);
  const headerLen = high * 4294967296 + low;

  if (headerLen <= 0 || 8 + headerLen > buffer.byteLength) {
    throw new Error(`Invalid safetensors header length: ${headerLen}`);
  }

  const headerBytes = new Uint8Array(buffer, 8, headerLen);
  const headerJson = JSON.parse(TEXT_DECODER.decode(headerBytes));
  const metadata = headerJson.__metadata__ || {};
  const dataOffsetBase = 8 + headerLen;

  const tensors = {};
  for (const [name, info] of Object.entries(headerJson)) {
    if (name === "__metadata__") continue;
    const { dtype, shape, data_offsets: offsets } = info;
    const byteStart = dataOffsetBase + offsets[0];
    const byteEnd = dataOffsetBase + offsets[1];
    const slice = buffer.slice(byteStart, byteEnd);

    let data;
    if (dtype === "F32") {
      data = new Float32Array(slice);
    } else if (dtype === "F16") {
      const raw = new Uint16Array(slice);
      data = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) {
        data[i] = float16ToFloat32(raw[i]);
      }
    } else {
      throw new Error(`Unsupported tensor dtype '${dtype}' for '${name}'.`);
    }

    tensors[name] = { dtype, shape, data };
  }

  return { metadata, tensors };
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function matvecAdd(input, weightTensor, biasTensor) {
  const outFeatures = weightTensor.shape[0];
  const inFeatures = weightTensor.shape[1];
  const w = weightTensor.data;
  const b = biasTensor.data;
  const out = new Float32Array(outFeatures);

  for (let o = 0; o < outFeatures; o++) {
    let acc = b[o];
    const rowOffset = o * inFeatures;
    for (let i = 0; i < inFeatures; i++) {
      acc += w[rowOffset + i] * input[i];
    }
    out[o] = acc;
  }
  return out;
}

/**
 * Exact PyTorch nn.GRU single-step cell with [r, z, n] gate layout.
 */
function gruStep(input, hPrev, wIH, bIH, wHH, bHH) {
  const hiddenSize = hPrev.length;
  const gi = matvecAdd(input, wIH, bIH);
  const gh = matvecAdd(hPrev, wHH, bHH);
  const hNew = new Float32Array(hiddenSize);

  for (let i = 0; i < hiddenSize; i++) {
    const r = sigmoid(gi[i] + gh[i]);
    const z = sigmoid(gi[hiddenSize + i] + gh[hiddenSize + i]);
    const n = Math.tanh(gi[2 * hiddenSize + i] + r * gh[2 * hiddenSize + i]);
    hNew[i] = (1 - z) * n + z * hPrev[i];
  }
  return hNew;
}

function sampleFromLogits(logits, temperature, topK) {
  if (temperature <= 0.05) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  const indexed = [];
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > -1e8) {
      indexed.push({ idx: i, val: logits[i] / temperature });
    }
  }
  indexed.sort((a, b) => b.val - a.val);
  const pool = topK > 0 ? indexed.slice(0, Math.min(topK, indexed.length)) : indexed;

  const maxLogit = pool[0].val;
  let sum = 0;
  const probs = pool.map((item) => {
    const p = Math.exp(item.val - maxLogit);
    sum += p;
    return p;
  });

  let r = Math.random() * sum;
  for (let i = 0; i < pool.length; i++) {
    r -= probs[i];
    if (r <= 0) return pool[i].idx;
  }
  return pool[0].idx;
}

export class SlorpInferenceEngine {
  constructor(safetensorsBuffer) {
    const parsed = parseSafetensors(safetensorsBuffer);
    this.tensors = parsed.tensors;
    this.rawMetadata = parsed.metadata;

    if (
      this.rawMetadata.format !== "slorp-char-gen-v3" &&
      this.rawMetadata.format !== "slorp-char-gen-v2"
    ) {
      throw new Error(
        `Model format '${this.rawMetadata.format || "v1"}' is unsupported. Re-run ./scripts/run_in_colab.sh to export slorp-char-gen-v3.`
      );
    }

    this.arch = JSON.parse(this.rawMetadata.arch || "{}");
    this.charVocab = JSON.parse(this.rawMetadata.char_vocab || "[]");
    this.metrics = JSON.parse(this.rawMetadata.metrics || "{}");

    this.maxLen = this.arch.max_len || 14;
    this.embDim = this.arch.emb_dim || 16;
    this.encDim = this.arch.enc_dim || 24;
    this.ctxDim = this.arch.ctx_dim || 32;
    this.decDim = this.arch.dec_dim || 48;

    this.charToId = new Map(this.charVocab.map((ch, idx) => [ch, idx]));
    this.padId = this.charToId.get("<pad>") ?? 0;
    this.bosId = this.charToId.get("<bos>") ?? 1;
    this.eosId = this.charToId.get("<eos>") ?? 2;
    this.unkId = this.charToId.get("<unk>") ?? 3;
  }

  getEmbedding(tokenId) {
    const embWeight = this.tensors["char_emb.weight"].data;
    const offset = tokenId * this.embDim;
    return embWeight.subarray(offset, offset + this.embDim);
  }

  encodeWord(text) {
    const clean = String(text || "").trim().toLowerCase().slice(0, this.maxLen);
    const ids = clean.length
      ? Array.from(clean, (ch) =>
          this.charToId.has(ch) ? this.charToId.get(ch) : this.unkId
        )
      : [this.unkId];

    let h = new Float32Array(this.encDim);
    for (const id of ids) {
      h = gruStep(
        this.getEmbedding(id),
        h,
        this.tensors["enc_gru.weight_ih_l0"],
        this.tensors["enc_gru.bias_ih_l0"],
        this.tensors["enc_gru.weight_hh_l0"],
        this.tensors["enc_gru.bias_hh_l0"]
      );
    }
    return h;
  }

  buildContext(wordA, wordB) {
    const va = this.encodeWord(wordA);
    const vb = this.encodeWord(wordB);
    const fused = new Float32Array(this.encDim * 3);
    for (let i = 0; i < this.encDim; i++) {
      fused[i] = va[i] + vb[i];
      fused[this.encDim + i] = Math.abs(va[i] - vb[i]);
      fused[this.encDim * 2 + i] = va[i] * vb[i];
    }
    const pre = matvecAdd(
      fused,
      this.tensors["fuse_fc.weight"],
      this.tensors["fuse_fc.bias"]
    );
    const ctx = new Float32Array(pre.length);
    for (let i = 0; i < pre.length; i++) {
      ctx[i] = Math.tanh(pre[i]);
    }
    return ctx;
  }

  generateOnce(ctx, temperature, topK) {
    const h0Pre = matvecAdd(
      ctx,
      this.tensors["dec_init.weight"],
      this.tensors["dec_init.bias"]
    );
    let h = new Float32Array(h0Pre.length);
    for (let i = 0; i < h0Pre.length; i++) {
      h[i] = Math.tanh(h0Pre[i]);
    }

    let curId = this.bosId;
    const chars = [];
    const decInput = new Float32Array(this.embDim + this.ctxDim);
    decInput.set(ctx, this.embDim);

    for (let step = 0; step < this.maxLen; step++) {
      decInput.set(this.getEmbedding(curId), 0);
      h = gruStep(
        decInput,
        h,
        this.tensors["dec_gru.weight_ih_l0"],
        this.tensors["dec_gru.bias_ih_l0"],
        this.tensors["dec_gru.weight_hh_l0"],
        this.tensors["dec_gru.bias_hh_l0"]
      );

      const logits = matvecAdd(
        h,
        this.tensors["out_proj.weight"],
        this.tensors["out_proj.bias"]
      );

      logits[this.padId] = -1e9;
      logits[this.bosId] = -1e9;
      logits[this.unkId] = -1e9;
      if (step < 3) logits[this.eosId] = -1e9;

      const nextId = sampleFromLogits(logits, temperature, topK);
      if (nextId === this.eosId) break;
      chars.push(this.charVocab[nextId] || "");
      curId = nextId;
    }

    return chars.join("");
  }

  predict(wordA, wordB, { temperature = 0.85, topK = 8 } = {}) {
    const cleanA = String(wordA || "").trim().toLowerCase();
    const cleanB = String(wordB || "").trim().toLowerCase();
    const ctx = this.buildContext(cleanA, cleanB);

    let inventedWord = "";
    for (let attempt = 0; attempt < 5; attempt++) {
      inventedWord = this.generateOnce(ctx, temperature, topK);
      if (inventedWord && inventedWord !== cleanA && inventedWord !== cleanB) {
        break;
      }
    }

    return {
      inputA: cleanA,
      inputB: cleanB,
      inventedWord,
      temperature,
      topK,
    };
  }
}
