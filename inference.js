/**
 * Dependencyless browser Safetensors parser & Deep Neural Network inference engine
 * for SlorpCharNet (Third Option Inventer).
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

/**
 * Parse a binary .safetensors ArrayBuffer into tensors and header metadata.
 * @param {ArrayBuffer} buffer
 */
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

function linear(input, weightTensor, biasTensor, relu = false) {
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
    out[o] = relu && acc < 0 ? 0 : acc;
  }
  return out;
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const val = Math.exp(logits[i] - maxVal);
    exps[i] = val;
    sum += val;
  }
  for (let i = 0; i < exps.length; i++) {
    exps[i] /= sum || 1;
  }
  return exps;
}

export class SlorpInferenceEngine {
  /**
   * @param {ArrayBuffer} safetensorsBuffer
   */
  constructor(safetensorsBuffer) {
    const parsed = parseSafetensors(safetensorsBuffer);
    this.tensors = parsed.tensors;
    this.rawMetadata = parsed.metadata;

    this.arch = JSON.parse(this.rawMetadata.arch || "{}");
    this.charVocab = JSON.parse(this.rawMetadata.char_vocab || "[]");
    this.wordVocab = JSON.parse(this.rawMetadata.word_vocab || "[]");
    this.triplets = JSON.parse(this.rawMetadata.triplets || "[]");
    this.dsSummary = JSON.parse(this.rawMetadata.ds_summary || "{}");
    this.metrics = JSON.parse(this.rawMetadata.metrics || "{}");

    this.maxLen = this.arch.max_len || 12;
    this.embDim = this.arch.emb_dim || 16;
    this.charToId = new Map(this.charVocab.map((ch, idx) => [ch, idx]));
    this.padId = this.charToId.get("<pad>") ?? 0;
    this.unkId = this.charToId.get("<unk>") ?? 1;
  }

  encodeText(text) {
    const clean = String(text || "").trim().toLowerCase().slice(0, this.maxLen);
    const ids = new Int32Array(this.maxLen);
    ids.fill(this.padId);
    for (let i = 0; i < clean.length; i++) {
      ids[i] = this.charToId.has(clean[i]) ? this.charToId.get(clean[i]) : this.unkId;
    }
    return ids;
  }

  encodeWord(text) {
    const ids = this.encodeText(text);
    const embWeight = this.tensors["char_emb.weight"].data;
    const flat = new Float32Array(this.maxLen * this.embDim);

    for (let pos = 0; pos < this.maxLen; pos++) {
      const tokenId = ids[pos];
      const srcOffset = tokenId * this.embDim;
      const dstOffset = pos * this.embDim;
      for (let d = 0; d < this.embDim; d++) {
        flat[dstOffset + d] = embWeight[srcOffset + d];
      }
    }

    const h1 = linear(
      flat,
      this.tensors["enc_fc1.weight"],
      this.tensors["enc_fc1.bias"],
      true
    );
    return linear(
      h1,
      this.tensors["enc_fc2.weight"],
      this.tensors["enc_fc2.bias"],
      true
    );
  }

  /**
   * Run slorp(wordA, wordB) inference on the browser CPU.
   */
  predict(wordA, wordB) {
    const va = this.encodeWord(wordA);
    const vb = this.encodeWord(wordB);
    const encDim = va.length;

    // Symmetric fusion: [va + vb, |va - vb|, va * vb]
    const fused = new Float32Array(encDim * 3);
    for (let i = 0; i < encDim; i++) {
      fused[i] = va[i] + vb[i];
      fused[encDim + i] = Math.abs(va[i] - vb[i]);
      fused[encDim * 2 + i] = va[i] * vb[i];
    }

    let h = linear(
      fused,
      this.tensors["fuse_in.weight"],
      this.tensors["fuse_in.bias"],
      true
    );

    // Residual block 1
    const r1a = linear(
      h,
      this.tensors["res1_fc1.weight"],
      this.tensors["res1_fc1.bias"],
      true
    );
    const r1b = linear(
      r1a,
      this.tensors["res1_fc2.weight"],
      this.tensors["res1_fc2.bias"],
      false
    );
    const h1 = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const val = h[i] + r1b[i];
      h1[i] = val > 0 ? val : 0;
    }

    // Residual block 2
    const r2a = linear(
      h1,
      this.tensors["res2_fc1.weight"],
      this.tensors["res2_fc1.bias"],
      true
    );
    const r2b = linear(
      r2a,
      this.tensors["res2_fc2.weight"],
      this.tensors["res2_fc2.bias"],
      false
    );
    const h2 = new Float32Array(h1.length);
    for (let i = 0; i < h1.length; i++) {
      const val = h1[i] + r2b[i];
      h2[i] = val > 0 ? val : 0;
    }

    // Word classification head
    const wordLogits = linear(
      h2,
      this.tensors["word_head.weight"],
      this.tensors["word_head.bias"],
      false
    );
    const wordProbs = softmax(wordLogits);
    const rankedWords = this.wordVocab
      .map((word, idx) => ({ word, prob: wordProbs[idx] }))
      .sort((x, y) => y.prob - x.prob);

    // Character decoder head
    const charFlatLogits = linear(
      h2,
      this.tensors["char_head.weight"],
      this.tensors["char_head.bias"],
      false
    );
    const charVocabSize = this.charVocab.length;
    const decodedChars = [];
    const charSteps = [];

    for (let pos = 0; pos < this.maxLen; pos++) {
      const slice = charFlatLogits.subarray(
        pos * charVocabSize,
        (pos + 1) * charVocabSize
      );
      const probs = softmax(slice);
      let bestIdx = 0;
      for (let c = 1; c < probs.length; c++) {
        if (probs[c] > probs[bestIdx]) bestIdx = c;
      }
      const token = this.charVocab[bestIdx] || "<unk>";
      charSteps.push({ pos, token, prob: probs[bestIdx] });
      if (token !== "<pad>" && token !== "<unk>") {
        decodedChars.push(token);
      }
    }

    return {
      inputA: wordA,
      inputB: wordB,
      topWord: rankedWords[0]?.word || "",
      topConfidence: rankedWords[0]?.prob || 0,
      rankedWords,
      inventedWord: decodedChars.join(""),
      charSteps,
    };
  }
}
