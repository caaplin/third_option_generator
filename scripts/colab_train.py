#!/usr/bin/env python3
"""Colab-only Data Science & Char-level Generative DL training (v2) for slorp(a, b) -> c.

Run ONLY inside Google Colab via `scripts/run_in_colab.sh` (or `colab exec`).

v2 upgrades from the overfit v1 MLP to an autoregressive character-level
Generative GRU (`SlorpCharGenV2`) trained with input char-dropout, latent
noise, dropout, weight decay, and label smoothing so it generalizes and invents
novel third-option words character by character.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

if "__file__" in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
else:
    SCRIPT_DIR = Path.cwd() / "scripts"
for candidate in (SCRIPT_DIR, Path.cwd(), Path("/content/scripts"), Path("/content")):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from create_training_set import build_datasets, parse_triplets_yaml, write_outputs


def run_data_science_analysis(data_dir: Path) -> dict[str, Any]:
    """Explore textual correlations distinguishing third options & slorp pairs."""
    word_df = pd.read_csv(data_dir / "word_stats.csv")
    pair_df = pd.read_csv(data_dir / "text_features.csv")

    numeric_word_cols = [
        "length",
        "vowel_count",
        "consonant_count",
        "vowel_ratio",
        "unique_char_ratio",
        "ascii_mean",
        "ascii_std",
        "first_char_ord",
        "last_char_ord",
        "has_double_letter",
    ]
    word_correlations: dict[str, float] = {}
    for col in numeric_word_cols:
        series = word_df[col]
        if series.std() > 0:
            word_correlations[col] = round(
                float(word_df["is_third_option"].corr(series)), 4
            )
        else:
            word_correlations[col] = 0.0

    grouped_word_means = (
        word_df.groupby("role")[numeric_word_cols]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )

    pair_numeric_cols = [
        "len_a",
        "len_b",
        "len_c",
        "len_diff_ab",
        "len_mean_ab",
        "vowel_ratio_c",
        "jaccard_ab",
        "jaccard_ac",
        "jaccard_bc",
        "lev_ab",
        "lev_ac",
        "lev_bc",
    ]
    pair_correlations: dict[str, float] = {}
    for col in pair_numeric_cols:
        series = pair_df[col]
        if series.std() > 0:
            pair_correlations[col] = round(
                float(pair_df["target_is_third_option"].corr(series)), 4
            )
        else:
            pair_correlations[col] = 0.0

    symmetry_notes = []
    for tid, grp in word_df.groupby("triplet_id"):
        third = grp[grp["is_third_option"] == 1].iloc[0]
        conv = grp[grp["is_third_option"] == 0]
        symmetry_notes.append(
            {
                "triplet_id": int(tid),
                "third_word": str(third["word"]),
                "conventional_words": conv["word"].tolist(),
                "third_length": int(third["length"]),
                "conventional_mean_length": round(float(conv["length"].mean()), 2),
                "third_vowel_ratio": float(third["vowel_ratio"]),
                "conventional_mean_vowel_ratio": round(
                    float(conv["vowel_ratio"].mean()), 4
                ),
            }
        )

    report = {
        "num_words": int(len(word_df)),
        "num_pairs": int(len(pair_df)),
        "word_correlations_with_is_third_option": word_correlations,
        "grouped_word_means_by_role": grouped_word_means,
        "pair_correlations_with_target_is_third": pair_correlations,
        "triplet_comparisons": symmetry_notes,
        "top_word_signals": sorted(
            word_correlations.items(), key=lambda kv: abs(kv[1]), reverse=True
        )[:5],
    }

    (data_dir / "ds_correlation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


class SlorpCharGenV2(nn.Module):
    """Regularized autoregressive char-level generative GRU conditioned on (a, b)."""

    def __init__(
        self,
        char_vocab_size: int,
        max_len: int = 14,
        emb_dim: int = 16,
        enc_dim: int = 24,
        ctx_dim: int = 32,
        dec_dim: int = 48,
        dropout_p: float = 0.30,
    ) -> None:
        super().__init__()
        self.char_vocab_size = char_vocab_size
        self.max_len = max_len
        self.emb_dim = emb_dim
        self.enc_dim = enc_dim
        self.ctx_dim = ctx_dim
        self.dec_dim = dec_dim

        self.char_emb = nn.Embedding(char_vocab_size, emb_dim)
        self.enc_gru = nn.GRU(emb_dim, enc_dim, batch_first=True)
        self.fuse_fc = nn.Linear(enc_dim * 3, ctx_dim)

        self.dec_init = nn.Linear(ctx_dim, dec_dim)
        self.dec_gru = nn.GRU(emb_dim + ctx_dim, dec_dim, batch_first=True)
        self.out_proj = nn.Linear(dec_dim, char_vocab_size)
        self.drop = nn.Dropout(dropout_p)

    def encode_word(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.char_emb(ids)
        out, _ = self.enc_gru(emb)
        last_idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(ids.size(0), device=ids.device)
        return out[batch_idx, last_idx]

    def build_context(
        self,
        a_ids: torch.Tensor,
        a_lens: torch.Tensor,
        b_ids: torch.Tensor,
        b_lens: torch.Tensor,
        latent_noise: float = 0.0,
    ) -> torch.Tensor:
        va = self.encode_word(a_ids, a_lens)
        vb = self.encode_word(b_ids, b_lens)
        fused = torch.cat([va + vb, torch.abs(va - vb), va * vb], dim=-1)
        fused = self.drop(fused)
        ctx = torch.tanh(self.fuse_fc(fused))
        if self.training and latent_noise > 0.0:
            ctx = ctx + torch.randn_like(ctx) * latent_noise
        return ctx

    def forward(
        self,
        a_ids: torch.Tensor,
        a_lens: torch.Tensor,
        b_ids: torch.Tensor,
        b_lens: torch.Tensor,
        dec_in_ids: torch.Tensor,
        latent_noise: float = 0.15,
    ) -> torch.Tensor:
        ctx = self.build_context(a_ids, a_lens, b_ids, b_lens, latent_noise=latent_noise)
        h0 = torch.tanh(self.dec_init(ctx)).unsqueeze(0)  # [1, B, dec_dim]
        dec_emb = self.drop(self.char_emb(dec_in_ids))  # [B, T, emb_dim]
        ctx_rep = ctx.unsqueeze(1).expand(-1, dec_in_ids.size(1), -1)
        dec_in = torch.cat([dec_emb, ctx_rep], dim=-1)
        dec_out, _ = self.dec_gru(dec_in, h0)
        return self.out_proj(self.drop(dec_out))

    @torch.no_grad()
    def generate(
        self,
        a_text: str,
        b_text: str,
        char_to_id: dict[str, int],
        id_to_char: list[str],
        temperature: float = 0.85,
        top_k: int = 5,
    ) -> str:
        self.eval()
        device = next(self.parameters()).device
        a_ids, a_len = encode_input_word(a_text, char_to_id, self.max_len)
        b_ids, b_len = encode_input_word(b_text, char_to_id, self.max_len)

        ctx = self.build_context(
            torch.tensor([a_ids], dtype=torch.long, device=device),
            torch.tensor([a_len], dtype=torch.long, device=device),
            torch.tensor([b_ids], dtype=torch.long, device=device),
            torch.tensor([b_len], dtype=torch.long, device=device),
            latent_noise=0.0,
        )
        h = torch.tanh(self.dec_init(ctx)).unsqueeze(0)
        cur = torch.tensor([[char_to_id["<bos>"]]], dtype=torch.long, device=device)

        pad_id = char_to_id["<pad>"]
        bos_id = char_to_id["<bos>"]
        unk_id = char_to_id["<unk>"]
        eos_id = char_to_id["<eos>"]

        chars: list[str] = []
        for step in range(self.max_len):
            emb = self.char_emb(cur)
            dec_in = torch.cat([emb, ctx.unsqueeze(1)], dim=-1)
            out, h = self.dec_gru(dec_in, h)
            logits = self.out_proj(out[:, -1, :]).squeeze(0)
            logits[pad_id] = -1e9
            logits[bos_id] = -1e9
            logits[unk_id] = -1e9
            if step < 3:
                logits[eos_id] = -1e9

            if temperature <= 0.05:
                next_id = int(logits.argmax().item())
            else:
                scaled = logits / temperature
                if top_k > 0:
                    vals, idxs = torch.topk(scaled, min(top_k, scaled.numel()))
                    probs = F.softmax(vals, dim=-1)
                    choice = int(torch.multinomial(probs, 1).item())
                    next_id = int(idxs[choice].item())
                else:
                    probs = F.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, 1).item())

            if next_id == eos_id:
                break
            chars.append(id_to_char[next_id])
            cur = torch.tensor([[next_id]], dtype=torch.long, device=device)

        return "".join(chars)


def encode_input_word(
    text: str, char_to_id: dict[str, int], max_len: int
) -> tuple[list[int], int]:
    unk_id = char_to_id["<unk>"]
    pad_id = char_to_id["<pad>"]
    clean = text.lower().strip()[:max_len]
    ids = [char_to_id.get(ch, unk_id) for ch in clean]
    length = max(1, len(ids))
    if not ids:
        ids = [unk_id]
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return ids, length


def encode_target_seq(
    text: str, char_to_id: dict[str, int], max_len: int
) -> tuple[list[int], list[int]]:
    pad_id = char_to_id["<pad>"]
    bos_id = char_to_id["<bos>"]
    eos_id = char_to_id["<eos>"]
    unk_id = char_to_id["<unk>"]

    body = [char_to_id.get(ch, unk_id) for ch in text.lower().strip()[: max_len - 2]]
    dec_in = [bos_id] + body
    dec_tgt = body + [eos_id]

    seq_len = max_len - 1
    dec_in = (dec_in + [pad_id] * seq_len)[:seq_len]
    dec_tgt = (dec_tgt + [pad_id] * seq_len)[:seq_len]
    return dec_in, dec_tgt


def apply_char_dropout(
    ids_batch: torch.Tensor, lengths: torch.Tensor, unk_id: int, prob: float = 0.18
) -> torch.Tensor:
    if prob <= 0.0:
        return ids_batch
    noisy = ids_batch.clone()
    rand = torch.rand_like(noisy.float())
    for i in range(noisy.size(0)):
        L = int(lengths[i].item())
        if L <= 2:
            continue
        for pos in range(L):
            if rand[i, pos] < prob:
                noisy[i, pos] = unk_id
    return noisy


def save_safetensors_portable(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Save tensors to .safetensors using `safetensors` or a built-in binary fallback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    try:
        from safetensors.torch import save_file  # type: ignore

        save_file(cpu_tensors, str(out_path), metadata=metadata)
        return
    except ImportError:
        pass

    header: dict[str, Any] = {"__metadata__": metadata}
    raw_chunks: list[bytes] = []
    offset = 0
    for name, tensor in cpu_tensors.items():
        arr = tensor.numpy().astype(np.float32, copy=False)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        raw_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad_len

    with out_path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in raw_chunks:
            fp.write(chunk)


def train_v2_generative(
    pairs: list[dict[str, Any]],
    vocab: dict[str, Any],
    triplets: list[dict[str, Any]],
    ds_report: dict[str, Any],
    model_path: Path,
    epochs: int = 240,
    lr: float = 4e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train v2 regularized autoregressive char generator (avoids overfit collapse)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id = vocab["char_to_id"]
    char_vocab = vocab["char_vocab"]
    max_len = int(vocab["max_len"])
    pad_id = char_to_id["<pad>"]
    unk_id = char_to_id["<unk>"]

    a_list, a_lens_list = [], []
    b_list, b_lens_list = [], []
    dec_in_list, dec_tgt_list, weights_list = [], [], []

    for p in pairs:
        ai, al = encode_input_word(p["i"][0], char_to_id, max_len)
        bi, bl = encode_input_word(p["i"][1], char_to_id, max_len)
        di, dt = encode_target_seq(p["o"][0], char_to_id, max_len)
        a_list.append(ai)
        a_lens_list.append(al)
        b_list.append(bi)
        b_lens_list.append(bl)
        dec_in_list.append(di)
        dec_tgt_list.append(dt)
        # Emphasize inventing third-option outputs slightly over conventional reversals
        weights_list.append(1.75 if p.get("target_is_third_option") else 1.0)

    a_tensor = torch.tensor(a_list, dtype=torch.long, device=device)
    a_lens = torch.tensor(a_lens_list, dtype=torch.long, device=device)
    b_tensor = torch.tensor(b_list, dtype=torch.long, device=device)
    b_lens = torch.tensor(b_lens_list, dtype=torch.long, device=device)
    dec_in = torch.tensor(dec_in_list, dtype=torch.long, device=device)
    dec_tgt = torch.tensor(dec_tgt_list, dtype=torch.long, device=device)
    sample_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)

    model = SlorpCharGenV2(
        char_vocab_size=len(char_vocab),
        max_len=max_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    history: list[dict[str, float]] = []

    final_loss = math.inf
    token_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        noisy_a = apply_char_dropout(a_tensor, a_lens, unk_id, prob=0.18)
        noisy_b = apply_char_dropout(b_tensor, b_lens, unk_id, prob=0.18)

        logits = model(
            noisy_a, a_lens, noisy_b, b_lens, dec_in, latent_noise=0.18
        )  # [B, T, V]

        B, T, V = logits.shape
        per_tok = F.cross_entropy(
            logits.view(B * T, V),
            dec_tgt.view(B * T),
            ignore_index=pad_id,
            label_smoothing=0.14,
            reduction="none",
        ).view(B, T)
        mask = (dec_tgt != pad_id).float()
        per_sample = (per_tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        loss = (per_sample * sample_weights).sum() / sample_weights.sum()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            model.eval()
            clean_logits = model(
                a_tensor, a_lens, b_tensor, b_lens, dec_in, latent_noise=0.0
            )
            preds = clean_logits.argmax(dim=-1)
            valid = dec_tgt != pad_id
            token_acc = float(((preds == dec_tgt) & valid).sum().item() / valid.sum().item())
            final_loss = float(loss.item())

        if epoch == 1 or epoch % 40 == 0 or epoch == epochs:
            history.append(
                {
                    "epoch": epoch,
                    "loss": round(final_loss, 4),
                    "char_token_acc": round(token_acc, 4),
                }
            )
            print(
                f"[Epoch {epoch:3d}] regularized_loss={final_loss:.4f} "
                f"char_token_acc={token_acc*100:.1f}%"
            )

    # Evaluate creative generation on unseen pairs right on Colab
    unseen_tests = [("fire", "water"), ("up", "down"), ("coffee", "tea"), ("cold", "hot")]
    sample_generations: dict[str, list[str]] = {}
    for a_w, b_w in unseen_tests:
        gens = [
            model.generate(a_w, b_w, char_to_id, char_vocab, temperature=0.85, top_k=5)
            for _ in range(4)
        ]
        sample_generations[f"{a_w}+{b_w}"] = gens
        print(f"Sampled ({a_w}, {b_w}) -> {gens}")

    param_count = sum(p.numel() for p in model.parameters())
    metrics = {
        "experiment": "v2_char_gen_regularized",
        "device": str(device),
        "num_params": param_count,
        "num_train_pairs": len(pairs),
        "final_loss": round(final_loss, 4),
        "char_token_accuracy": round(token_acc, 4),
        "epochs_run": epochs,
        "history": history,
        "sample_generations": sample_generations,
    }

    metadata = {
        "format": "slorp-char-gen-v2",
        "arch": json.dumps(
            {
                "char_vocab_size": len(char_vocab),
                "max_len": max_len,
                "emb_dim": model.emb_dim,
                "enc_dim": model.enc_dim,
                "ctx_dim": model.ctx_dim,
                "dec_dim": model.dec_dim,
            }
        ),
        "char_vocab": json.dumps(char_vocab),
        "triplets": json.dumps([t["words"] for t in triplets]),
        "ds_summary": json.dumps(
            {
                "top_word_signals": ds_report["top_word_signals"],
                "word_correlations": ds_report["word_correlations_with_is_third_option"],
            }
        ),
        "metrics": json.dumps(metrics),
    }

    save_safetensors_portable(model.state_dict(), metadata, model_path)
    file_size = model_path.stat().st_size
    print(f"Saved v2 model to '{model_path}' ({file_size:,} bytes, {param_count:,} params).")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab-only data science + v2 generative char-level DNN training."
    )
    parser.add_argument(
        "--yaml", type=Path, default=Path("third_options_so_far.yaml")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("model/third_option_model.safetensors"),
    )
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--lr", type=float, default=4e-3)
    args, _ = parser.parse_known_args()

    triplets = parse_triplets_yaml(args.yaml)
    bundle = build_datasets(triplets, max_len=14)
    write_outputs(bundle, args.data_dir)

    print("=== Data Science Correlation Analysis ===")
    ds_report = run_data_science_analysis(args.data_dir)
    print(json.dumps(ds_report, indent=2))

    print("\n=== Experiment 2 (v2): Regularized Autoregressive Char Generator ===")
    metrics = train_v2_generative(
        pairs=bundle["pairs"],
        vocab=bundle["vocab"],
        triplets=triplets,
        ds_report=ds_report,
        model_path=args.model_out,
        epochs=args.epochs,
        lr=args.lr,
    )
    (args.data_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
