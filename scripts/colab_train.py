#!/usr/bin/env python3
"""Colab-only Data Science & Char-level Rule-Learning Generative AI (v3).

Run ONLY inside Google Colab via `scripts/run_in_colab.sh` (or `colab exec`).

v3 addresses memorization in v2 by separating:
  1. Matching triplet pairs -> supervised cross-entropy completion.
  2. Unmatching / unseen pairs (cross-triplet pairs, near-miss substrings like
     'old' from 'cold', and synthetic a-z words) ->
       - Direct differentiable penalty on log P(known_word | a, b) for all
         memorized vocabulary words and input echoes.
       - Differentiable Gumbel-Softmax rule losses learned from data science:
         vowel_ratio (~0.27), input-scaled length, CV rhythm (no 3+ vowel or
         3+ consonant runs), and cross-pair diversity.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import string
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

VOWELS = set("aeiouy")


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


class SlorpCharGenV3(nn.Module):
    """Rule-learning autoregressive char-level generative GRU conditioned on (a, b)."""

    def __init__(
        self,
        char_vocab_size: int,
        max_len: int = 14,
        emb_dim: int = 16,
        enc_dim: int = 32,
        ctx_dim: int = 48,
        dec_dim: int = 64,
        dropout_p: float = 0.25,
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
        apply_drop: bool = True,
    ) -> torch.Tensor:
        va = self.encode_word(a_ids, a_lens)
        vb = self.encode_word(b_ids, b_lens)
        fused = torch.cat([va + vb, torch.abs(va - vb), va * vb], dim=-1)
        if apply_drop and self.training:
            fused = self.drop(fused)
        return torch.tanh(self.fuse_fc(fused))

    def decode_teacher_forced(
        self, ctx: torch.Tensor, dec_in_ids: torch.Tensor, apply_drop: bool = True
    ) -> torch.Tensor:
        h0 = torch.tanh(self.dec_init(ctx)).unsqueeze(0)
        dec_emb = self.char_emb(dec_in_ids)
        if apply_drop and self.training:
            dec_emb = self.drop(dec_emb)
        ctx_rep = ctx.unsqueeze(1).expand(-1, dec_in_ids.size(1), -1)
        dec_in = torch.cat([dec_emb, ctx_rep], dim=-1)
        dec_out, _ = self.dec_gru(dec_in, h0)
        if apply_drop and self.training:
            dec_out = self.drop(dec_out)
        return self.out_proj(dec_out)

    def rollout_gumbel(
        self,
        ctx: torch.Tensor,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        unk_id: int,
        rollout_steps: int = 10,
        tau: float = 0.85,
    ) -> torch.Tensor:
        """Differentiable autoregressive rollout returning [B, T, V] soft probs."""
        batch_size = ctx.size(0)
        device = ctx.device
        h = torch.tanh(self.dec_init(ctx)).unsqueeze(0)
        cur_emb = self.char_emb(
            torch.full((batch_size,), bos_id, dtype=torch.long, device=device)
        )

        step_probs: list[torch.Tensor] = []
        for step in range(rollout_steps):
            dec_in = torch.cat([cur_emb, ctx], dim=-1).unsqueeze(1)
            out, h = self.dec_gru(dec_in, h)
            logits = self.out_proj(out.squeeze(1))

            # Mask special tokens cleanly while keeping gradients intact
            mask = torch.zeros_like(logits)
            mask[:, pad_id] = -1e4
            mask[:, bos_id] = -1e4
            mask[:, unk_id] = -1e4
            if step < 3:
                mask[:, eos_id] = -1e4
            logits = logits + mask

            probs = F.gumbel_softmax(logits, tau=tau, hard=False, dim=-1)
            step_probs.append(probs)
            cur_emb = probs @ self.char_emb.weight

        return torch.stack(step_probs, dim=1)

    @torch.no_grad()
    def generate(
        self,
        a_text: str,
        b_text: str,
        char_to_id: dict[str, int],
        id_to_char: list[str],
        temperature: float = 0.85,
        top_k: int = 8,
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
            apply_drop=False,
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


def random_synthetic_word(rng: random.Random) -> str:
    """Sample pronounceable-ish random a-z word for unmatching input coverage."""
    vowels = "aeiouy"
    consonants = "bcdfghjklmnpqrstvwxz"
    length = rng.randint(2, 8)
    chars: list[str] = []
    use_vowel = rng.random() < 0.35
    for _ in range(length):
        chars.append(rng.choice(vowels if use_vowel else consonants))
        if use_vowel:
            use_vowel = rng.random() < 0.15
        else:
            use_vowel = rng.random() < 0.6
    return "".join(chars)


def build_unmatching_pool(
    triplets: list[dict[str, Any]], known_words: list[str], seed: int = 42
) -> list[tuple[str, str]]:
    """Build cross-triplet pairs, near-miss substring pairs, and random word pairs."""
    rng = random.Random(seed)
    matching_set = set()
    for t in triplets:
        ws = t["words"]
        for i in range(3):
            for j in range(3):
                if i != j:
                    matching_set.add((ws[i], ws[j]))

    pool: list[tuple[str, str]] = []
    # 1. All 108 non-matching ordered pairs from the 12 known words
    for a in known_words:
        for b in known_words:
            if a != b and (a, b) not in matching_set:
                pool.append((a, b))

    # 2. Near-miss substrings & single-char edits of known words (prevents 'old' -> 'cold/pord')
    substrings: list[str] = []
    for w in known_words:
        if len(w) >= 3:
            substrings.append(w[1:])
            substrings.append(w[:-1])
        if len(w) >= 4:
            substrings.append(w[1:-1])
            idx = rng.randrange(len(w))
            substrings.append(w[:idx] + rng.choice(string.ascii_lowercase) + w[idx + 1 :])

    for _ in range(180):
        a = rng.choice(substrings)
        b = rng.choice(substrings + known_words + [random_synthetic_word(rng)])
        if a != b and (a, b) not in matching_set:
            pool.append((a, b))

    # 3. Broad a-z synthetic word pairs
    for _ in range(240):
        a = random_synthetic_word(rng)
        b = random_synthetic_word(rng)
        if a != b and (a, b) not in matching_set:
            pool.append((a, b))

    return pool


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


def train_v3_rule_learner(
    pairs: list[dict[str, Any]],
    vocab: dict[str, Any],
    triplets: list[dict[str, Any]],
    ds_report: dict[str, Any],
    model_path: Path,
    epochs: int = 360,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train v3 rule-learning CharGRU with known-word penalty on unmatching pairs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    char_to_id = vocab["char_to_id"]
    char_vocab = vocab["char_vocab"]
    known_words = vocab["word_vocab"]
    max_len = int(vocab["max_len"])

    pad_id = char_to_id["<pad>"]
    bos_id = char_to_id["<bos>"]
    eos_id = char_to_id["<eos>"]
    unk_id = char_to_id["<unk>"]

    # Encode matching triplet pairs
    a_list, a_lens_list, b_list, b_lens_list = [], [], [], []
    dec_in_list, dec_tgt_list = [], []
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

    m_a = torch.tensor(a_list, dtype=torch.long, device=device)
    m_al = torch.tensor(a_lens_list, dtype=torch.long, device=device)
    m_b = torch.tensor(b_list, dtype=torch.long, device=device)
    m_bl = torch.tensor(b_lens_list, dtype=torch.long, device=device)
    m_din = torch.tensor(dec_in_list, dtype=torch.long, device=device)
    m_dtgt = torch.tensor(dec_tgt_list, dtype=torch.long, device=device)

    # Encode all known words to penalize generating them on unmatching pairs
    k_in_rows, k_tgt_rows = [], []
    for w in known_words:
        ki, kt = encode_target_seq(w, char_to_id, max_len)
        k_in_rows.append(ki)
        k_tgt_rows.append(kt)
    known_in = torch.tensor(k_in_rows, dtype=torch.long, device=device)  # [K, T]
    known_tgt = torch.tensor(k_tgt_rows, dtype=torch.long, device=device)  # [K, T]
    known_mask = (known_tgt != pad_id).float()
    K, T_seq = known_in.shape

    # Vowel & consonant masks over char_vocab for differentiable phonotactic rules
    is_vowel = torch.tensor(
        [1.0 if ch in VOWELS else 0.0 for ch in char_vocab],
        dtype=torch.float32,
        device=device,
    )
    is_cons = torch.tensor(
        [1.0 if (len(ch) == 1 and ch.isalpha() and ch not in VOWELS) else 0.0 for ch in char_vocab],
        dtype=torch.float32,
        device=device,
    )

    unmatching_pool = build_unmatching_pool(triplets, known_words, seed=seed)

    model = SlorpCharGenV3(
        char_vocab_size=len(char_vocab),
        max_len=max_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    history: list[dict[str, float]] = []
    batch_size_unmatch = 48

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # 1) Supervised loss on matching triplet pairs
        ctx_m = model.build_context(m_a, m_al, m_b, m_bl, apply_drop=True)
        logits_m = model.decode_teacher_forced(ctx_m, m_din, apply_drop=True)
        loss_match = F.cross_entropy(
            logits_m.view(-1, len(char_vocab)),
            m_dtgt.view(-1),
            ignore_index=pad_id,
            label_smoothing=0.08,
        )

        # 2) Unmatching batch: penalize known words + enforce third-option rules
        sampled = rng.sample(unmatching_pool, k=batch_size_unmatch)
        ua_l, ual_l, ub_l, ubl_l = [], [], [], []
        for a_str, b_str in sampled:
            ai, al = encode_input_word(a_str, char_to_id, max_len)
            bi, bl = encode_input_word(b_str, char_to_id, max_len)
            ua_l.append(ai)
            ual_l.append(al)
            ub_l.append(bi)
            ubl_l.append(bl)

        u_a = torch.tensor(ua_l, dtype=torch.long, device=device)
        u_al = torch.tensor(ual_l, dtype=torch.long, device=device)
        u_b = torch.tensor(ub_l, dtype=torch.long, device=device)
        u_bl = torch.tensor(ubl_l, dtype=torch.long, device=device)

        ctx_u = model.build_context(u_a, u_al, u_b, u_bl, apply_drop=True)

        # 2a) Known-word memorization penalty on unmatching pairs: push log P(w_k | a,b) <= -6.0
        ctx_bk = ctx_u.unsqueeze(1).expand(batch_size_unmatch, K, -1).reshape(batch_size_unmatch * K, -1)
        kin_bk = known_in.unsqueeze(0).expand(batch_size_unmatch, K, T_seq).reshape(batch_size_unmatch * K, T_seq)
        ktgt_bk = known_tgt.unsqueeze(0).expand(batch_size_unmatch, K, T_seq).reshape(batch_size_unmatch * K, T_seq)
        kmask_bk = known_mask.unsqueeze(0).expand(batch_size_unmatch, K, T_seq).reshape(batch_size_unmatch * K, T_seq)

        logits_bk = model.decode_teacher_forced(ctx_bk, kin_bk, apply_drop=False)
        lp_bk = F.log_softmax(logits_bk, dim=-1)
        tok_lp = lp_bk.gather(dim=-1, index=ktgt_bk.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * kmask_bk).sum(dim=-1)  # [B*K]
        loss_known_penalty = F.relu(seq_lp + 6.0).mean()

        # 2b) Differentiable Gumbel rollout for phonotactic & diversity rules
        P = model.rollout_gumbel(
            ctx_u,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            unk_id=unk_id,
            rollout_steps=10,
            tau=0.85,
        )  # [B, T, V]

        eos_p = P[:, :, eos_id]
        alive_cols = [torch.ones(batch_size_unmatch, device=device)]
        for t in range(1, P.size(1)):
            alive_cols.append(alive_cols[-1] * (1.0 - eos_p[:, t - 1]))
        alive = torch.stack(alive_cols, dim=1)  # [B, T]

        expected_len = alive.sum(dim=1)
        target_len = torch.clamp(0.5 * (u_al + u_bl).float() + 0.5, min=4.0, max=8.5)
        loss_len = F.mse_loss(expected_len, target_len)

        v_t = torch.matmul(P, is_vowel)  # [B, T]
        c_t = torch.matmul(P, is_cons)  # [B, T]
        vowel_ratio = (v_t * alive).sum(dim=1) / ((v_t + c_t) * alive).sum(dim=1).clamp(min=1.0)
        loss_vowel = ((vowel_ratio - 0.27) ** 2).mean()

        # No 3+ consecutive vowels or 3+ consecutive consonants; light repeat penalty
        loss_vvv = (v_t[:, :-2] * v_t[:, 1:-1] * v_t[:, 2:] * alive[:, 2:]).sum(dim=1).mean()
        loss_ccc = (c_t[:, :-2] * c_t[:, 1:-1] * c_t[:, 2:] * alive[:, 2:]).sum(dim=1).mean()
        loss_rep = (P[:, :-1, :] * P[:, 1:, :] * alive[:, 1:].unsqueeze(-1)).sum(dim=(1, 2)).mean()
        loss_rhythm = 2.0 * (loss_vvv + loss_ccc) + 0.4 * loss_rep

        # Cross-pair diversity: distinct unmatching inputs should produce distinct char profiles
        char_prof = (P * alive.unsqueeze(-1)).sum(dim=1) / alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        char_prof_norm = F.normalize(char_prof, p=2, dim=-1)
        sim = char_prof_norm @ char_prof_norm.T
        off_diag = 1.0 - torch.eye(batch_size_unmatch, device=device)
        loss_diversity = ((sim * off_diag) ** 2).mean()

        loss_rules = (
            0.35 * loss_len
            + 3.0 * loss_vowel
            + 1.5 * loss_rhythm
            + 3.5 * loss_diversity
        )

        total_loss = 1.4 * loss_match + 1.8 * loss_known_penalty + loss_rules
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch == 1 or epoch % 60 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                clean_ctx_m = model.build_context(m_a, m_al, m_b, m_bl, apply_drop=False)
                clean_logits_m = model.decode_teacher_forced(clean_ctx_m, m_din, apply_drop=False)
                preds = clean_logits_m.argmax(dim=-1)
                valid = m_dtgt != pad_id
                match_tok_acc = float(((preds == m_dtgt) & valid).sum().item() / valid.sum().item())

            entry = {
                "epoch": epoch,
                "total_loss": round(float(total_loss.item()), 4),
                "match_ce": round(float(loss_match.item()), 4),
                "known_pen": round(float(loss_known_penalty.item()), 4),
                "rule_loss": round(float(loss_rules.item()), 4),
                "match_tok_acc": round(match_tok_acc, 4),
            }
            history.append(entry)
            print(
                f"[Epoch {epoch:3d}] total={entry['total_loss']:.4f} "
                f"match_ce={entry['match_ce']:.4f} known_pen={entry['known_pen']:.4f} "
                f"rules={entry['rule_loss']:.4f} match_acc={match_tok_acc*100:.1f}%"
            )

    # Evaluate both matching completion and unmatching novelty WITHOUT JS filtering
    known_set = set(known_words)
    matching_checks = {}
    for a_w, b_w in [("cold", "hot"), ("awake", "asleep"), ("sun", "moon"), ("accept", "decline")]:
        matching_checks[f"{a_w}+{b_w}"] = model.generate(
            a_w, b_w, char_to_id, char_vocab, temperature=0.2, top_k=3
        )

    unmatching_probes = [
        ("old", "young"),
        ("fire", "water"),
        ("up", "down"),
        ("coffee", "tea"),
        ("fast", "slow"),
        ("hot", "moon"),
    ]
    sample_generations: dict[str, list[str]] = {}
    novel_count = 0
    total_probes = 0
    for a_w, b_w in unmatching_probes:
        gens = []
        for _ in range(10):
            g = model.generate(a_w, b_w, char_to_id, char_vocab, temperature=0.85, top_k=8)
            gens.append(g)
            total_probes += 1
            if g not in known_set and g != a_w and g != b_w and len(g) >= 3:
                novel_count += 1
        sample_generations[f"{a_w}+{b_w}"] = gens
        print(f"Unmatching ({a_w}, {b_w}) -> {gens[:6]}")

    novelty_rate = round(novel_count / max(1, total_probes), 4)
    print(f"Matching checks: {matching_checks}")
    print(f"Raw unmatching novelty rate: {novelty_rate*100:.1f}% ({novel_count}/{total_probes})")

    param_count = sum(p.numel() for p in model.parameters())
    metrics = {
        "experiment": "v3_char_rule_learner",
        "device": str(device),
        "num_params": param_count,
        "num_train_pairs": len(pairs),
        "epochs_run": epochs,
        "matching_checks": matching_checks,
        "unmatching_novelty_rate": novelty_rate,
        "sample_generations": sample_generations,
        "history": history,
    }

    metadata = {
        "format": "slorp-char-gen-v3",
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
        "known_words": json.dumps(known_words),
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
    print(f"Saved v3 model to '{model_path}' ({file_size:,} bytes, {param_count:,} params).")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab-only data science + v3 rule-learning CharGRU training."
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
    parser.add_argument("--epochs", type=int, default=360)
    parser.add_argument("--lr", type=float, default=3e-3)
    args, _ = parser.parse_known_args()

    triplets = parse_triplets_yaml(args.yaml)
    bundle = build_datasets(triplets, max_len=14)
    write_outputs(bundle, args.data_dir)

    print("=== Data Science Correlation Analysis ===")
    ds_report = run_data_science_analysis(args.data_dir)
    print(json.dumps(ds_report, indent=2))

    print("\n=== Experiment 3 (v3): Rule-Learning Char Generator ===")
    metrics = train_v3_rule_learner(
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
