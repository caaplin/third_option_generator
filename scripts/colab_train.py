#!/usr/bin/env python3
"""Colab-only Data Science & Deep Neural Network training script for slorp(a, b) -> c.

Run ONLY inside Google Colab (e.g. via `colab run scripts/colab_train.py` or
`colab exec -s <session> -f scripts/colab_train.py`).

Pipeline:
  1. Builds training datasets using `scripts/create_training_set.py`.
  2. Performs data science correlation analysis on the triplets & pair features.
  3. Trains a small character-level Deep Neural Network (non-LLM) designed to
     overfit the 24 training pairs in Experiment 1.
  4. Exports the trained weights + metadata into `model/third_option_model.safetensors`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
            corr = float(word_df["is_third_option"].corr(series))
            word_correlations[col] = round(corr, 4)
        else:
            word_correlations[col] = 0.0

    grouped_word_means = (
        word_df.groupby("role")[numeric_word_cols].mean().round(4).to_dict(orient="index")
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
            corr = float(pair_df["target_is_third_option"].corr(series))
            pair_correlations[col] = round(corr, 4)
        else:
            pair_correlations[col] = 0.0

    # Check phonetic/orthographic symmetry inside conventional pairs vs third options
    symmetry_notes = []
    for tid, grp in word_df.groupby("triplet_id"):
        third = grp[grp["is_third_option"] == 1].iloc[0]
        conv = grp[grp["is_third_option"] == 0]
        conv_len_mean = float(conv["length"].mean())
        conv_vowel_mean = float(conv["vowel_ratio"].mean())
        symmetry_notes.append(
            {
                "triplet_id": int(tid),
                "third_word": str(third["word"]),
                "conventional_words": conv["word"].tolist(),
                "third_length": int(third["length"]),
                "conventional_mean_length": round(conv_len_mean, 2),
                "third_vowel_ratio": float(third["vowel_ratio"]),
                "conventional_mean_vowel_ratio": round(conv_vowel_mean, 4),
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


class SlorpCharNet(nn.Module):
    """Small character-level Deep Neural Network (no LLM) for slorp(a, b) -> c.

    Encodes both input strings via a weight-tied character-sequence MLP, combines
    them with symmetric features [va + vb, |va - vb|, va * vb], passes through a
    2-block residual MLP, and predicts both word-class logits and character logits.
    """

    def __init__(
        self,
        char_vocab_size: int,
        word_vocab_size: int,
        max_len: int = 12,
        emb_dim: int = 16,
        enc_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.char_vocab_size = char_vocab_size
        self.word_vocab_size = word_vocab_size
        self.max_len = max_len
        self.emb_dim = emb_dim
        self.enc_dim = enc_dim
        self.hidden_dim = hidden_dim

        self.char_emb = nn.Embedding(char_vocab_size, emb_dim)
        self.enc_fc1 = nn.Linear(max_len * emb_dim, enc_dim)
        self.enc_fc2 = nn.Linear(enc_dim, enc_dim)

        self.fuse_in = nn.Linear(enc_dim * 3, hidden_dim)
        self.res1_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res2_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res2_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.word_head = nn.Linear(hidden_dim, word_vocab_size)
        self.char_head = nn.Linear(hidden_dim, max_len * char_vocab_size)

    def encode_word(self, char_ids: torch.Tensor) -> torch.Tensor:
        emb = self.char_emb(char_ids).reshape(char_ids.size(0), -1)
        h = F.relu(self.enc_fc1(emb))
        return F.relu(self.enc_fc2(h))

    def forward(
        self, a_ids: torch.Tensor, b_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        va = self.encode_word(a_ids)
        vb = self.encode_word(b_ids)

        # Symmetric combination enforces slorp(a, b) == slorp(b, a)
        fused = torch.cat([va + vb, torch.abs(va - vb), va * vb], dim=-1)
        h = F.relu(self.fuse_in(fused))

        r1 = F.relu(self.res1_fc1(h))
        h = F.relu(h + self.res1_fc2(r1))

        r2 = F.relu(self.res2_fc1(h))
        h = F.relu(h + self.res2_fc2(r2))

        word_logits = self.word_head(h)
        char_logits = self.char_head(h).view(-1, self.max_len, self.char_vocab_size)
        return word_logits, char_logits


def encode_text(text: str, char_to_id: dict[str, int], max_len: int) -> list[int]:
    unk_id = char_to_id["<unk>"]
    pad_id = char_to_id["<pad>"]
    ids = [char_to_id.get(ch, unk_id) for ch in text.lower().strip()[:max_len]]
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return ids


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

    # Pure-Python Safetensors v1 serializer for float32 tensors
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


def train_overfit_experiment(
    pairs: list[dict[str, Any]],
    vocab: dict[str, Any],
    triplets: list[dict[str, Any]],
    ds_report: dict[str, Any],
    model_path: Path,
    epochs: int = 1500,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment 1: Train SlorpCharNet to intentional 100% overfitting on all pairs."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id = vocab["char_to_id"]
    word_to_id = vocab["word_to_id"]
    max_len = int(vocab["max_len"])

    a_tensor = torch.tensor(
        [encode_text(p["i"][0], char_to_id, max_len) for p in pairs],
        dtype=torch.long,
        device=device,
    )
    b_tensor = torch.tensor(
        [encode_text(p["i"][1], char_to_id, max_len) for p in pairs],
        dtype=torch.long,
        device=device,
    )
    y_word = torch.tensor(
        [word_to_id[p["o"][0]] for p in pairs], dtype=torch.long, device=device
    )
    y_char = torch.tensor(
        [encode_text(p["o"][0], char_to_id, max_len) for p in pairs],
        dtype=torch.long,
        device=device,
    )

    model = SlorpCharNet(
        char_vocab_size=len(vocab["char_vocab"]),
        word_vocab_size=len(vocab["word_vocab"]),
        max_len=max_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history: list[dict[str, float]] = []

    final_loss = math.inf
    word_acc = 0.0
    char_seq_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        word_logits, char_logits = model(a_tensor, b_tensor)
        loss_word = F.cross_entropy(word_logits, y_word)
        loss_char = F.cross_entropy(
            char_logits.view(-1, len(vocab["char_vocab"])), y_char.view(-1)
        )
        loss = loss_word + loss_char
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pred_word = word_logits.argmax(dim=-1)
            word_acc = float((pred_word == y_word).float().mean().item())
            pred_char = char_logits.argmax(dim=-1)
            char_seq_acc = float((pred_char == y_char).all(dim=-1).float().mean().item())
            final_loss = float(loss.item())

        if epoch == 1 or epoch % 100 == 0 or (
            word_acc == 1.0 and char_seq_acc == 1.0 and final_loss < 1e-4
        ):
            history.append(
                {
                    "epoch": epoch,
                    "loss": round(final_loss, 6),
                    "word_acc": round(word_acc, 4),
                    "char_seq_acc": round(char_seq_acc, 4),
                }
            )
            print(
                f"[Epoch {epoch:4d}] loss={final_loss:.6f} "
                f"word_acc={word_acc*100:.1f}% char_seq_acc={char_seq_acc*100:.1f}%"
            )

        if word_acc == 1.0 and char_seq_acc == 1.0 and final_loss < 1e-4:
            print(f"Overfit target reached at epoch {epoch}!")
            break

    param_count = sum(p.numel() for p in model.parameters())
    metrics = {
        "experiment": "exp1_overfit",
        "device": str(device),
        "num_params": param_count,
        "num_train_pairs": len(pairs),
        "final_loss": round(final_loss, 6),
        "word_accuracy": round(word_acc, 4),
        "char_sequence_accuracy": round(char_seq_acc, 4),
        "epochs_run": history[-1]["epoch"] if history else epochs,
        "history": history,
    }

    metadata = {
        "format": "slorp-char-mlp-v1",
        "arch": json.dumps(
            {
                "char_vocab_size": len(vocab["char_vocab"]),
                "word_vocab_size": len(vocab["word_vocab"]),
                "max_len": max_len,
                "emb_dim": model.emb_dim,
                "enc_dim": model.enc_dim,
                "hidden_dim": model.hidden_dim,
            }
        ),
        "char_vocab": json.dumps(vocab["char_vocab"]),
        "word_vocab": json.dumps(vocab["word_vocab"]),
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
    print(f"Saved model to '{model_path}' ({file_size:,} bytes, {param_count:,} params).")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab-only data science + overfitting DL training for Third Option Inventer."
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
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=3e-3)
    args, _ = parser.parse_known_args()

    triplets = parse_triplets_yaml(args.yaml)
    bundle = build_datasets(triplets, max_len=12)
    write_outputs(bundle, args.data_dir)

    print("=== Data Science Correlation Analysis ===")
    ds_report = run_data_science_analysis(args.data_dir)
    print(json.dumps(ds_report, indent=2))

    print("\n=== Experiment 1: Overfitting Deep Neural Network ===")
    metrics = train_overfit_experiment(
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
