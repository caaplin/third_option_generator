#!/usr/bin/env python3
"""Create the slorp(a, b) -> c training dataset from third_options_so_far.yaml.

Intended for execution inside the Google Colab workflow (not local training).
Generates:
  - data/train_pairs.json: All ordered (a, b) -> c training pairs and metadata
  - data/train_pairs.jsonl: Line-delimited JSON records for inspection
  - data/vocab.json: Character and word vocabularies for the neural network
  - data/text_features.csv: Tabular textual features for data science correlation analysis
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
from pathlib import Path
from typing import Any


import string

VOWELS = set("aeiouy")
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
ALPHABET_TOKENS = list(string.ascii_lowercase) + ["-"]


def parse_triplets_yaml(yaml_path: Path) -> list[dict[str, Any]]:
    """Parse numbered triplet entries from third_options_so_far.yaml without hard deps."""
    raw = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw)
        triplets: list[dict[str, Any]] = []
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if isinstance(key, int) and isinstance(value, list) and len(value) == 3:
                    triplets.append(
                        {
                            "triplet_id": key,
                            "words": [str(w).strip().lower() for w in value],
                            "third_option": str(value[1]).strip().lower(),
                            "conventional_pair": [
                                str(value[0]).strip().lower(),
                                str(value[2]).strip().lower(),
                            ],
                        }
                    )
        if triplets:
            triplets.sort(key=lambda item: item["triplet_id"])
            return triplets
    except ImportError:
        pass

    # Fallback parser for standard numbered YAML lines: `1: ["hot", "pord", "cold"]`
    triplets = []
    line_pattern = re.compile(r'^\s*(\d+)\s*:\s*\[([^\]]+)\]\s*$')
    for line in raw.splitlines():
        match = line_pattern.match(line)
        if not match:
            continue
        triplet_id = int(match.group(1))
        items = [
            item.strip().strip('"').strip("'").lower()
            for item in match.group(2).split(",")
        ]
        if len(items) == 3:
            triplets.append(
                {
                    "triplet_id": triplet_id,
                    "words": items,
                    "third_option": items[1],
                    "conventional_pair": [items[0], items[2]],
                }
            )
    triplets.sort(key=lambda item: item["triplet_id"])
    return triplets


def word_text_stats(word: str) -> dict[str, Any]:
    """Compute textual/phonotactic features for a single token."""
    length = len(word)
    vowels = sum(1 for ch in word if ch in VOWELS)
    consonants = sum(1 for ch in word if ch.isalpha() and ch not in VOWELS)
    ascii_vals = [ord(ch) - ord("a") + 1 for ch in word if "a" <= ch <= "z"]
    ascii_mean = sum(ascii_vals) / len(ascii_vals) if ascii_vals else 0.0
    ascii_var = (
        sum((v - ascii_mean) ** 2 for v in ascii_vals) / len(ascii_vals)
        if ascii_vals
        else 0.0
    )
    bigrams = {word[idx : idx + 2] for idx in range(max(0, length - 1))}
    unique_chars = len(set(word))
    has_double = any(word[i] == word[i + 1] for i in range(max(0, length - 1)))
    return {
        "word": word,
        "length": length,
        "vowel_count": vowels,
        "consonant_count": consonants,
        "vowel_ratio": round(vowels / length, 4) if length else 0.0,
        "unique_char_ratio": round(unique_chars / length, 4) if length else 0.0,
        "ascii_sum": sum(ascii_vals),
        "ascii_mean": round(ascii_mean, 4),
        "ascii_std": round(math.sqrt(ascii_var), 4),
        "first_char_ord": ord(word[0]) - ord("a") + 1 if word else 0,
        "last_char_ord": ord(word[-1]) - ord("a") + 1 if word else 0,
        "has_double_letter": int(has_double),
        "bigram_count": len(bigrams),
    }


def char_jaccard(w1: str, w2: str) -> float:
    s1, s2 = set(w1), set(w2)
    if not s1 and not s2:
        return 1.0
    return round(len(s1 & s2) / len(s1 | s2), 4)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def build_datasets(triplets: list[dict[str, Any]], max_len: int = 14) -> dict[str, Any]:
    """Expand each triplet into all 6 ordered slorp(a, b) -> c pairs + vocab + features."""
    all_words = sorted({w for t in triplets for w in t["words"]})
    extra_chars = sorted(
        {ch for w in all_words for ch in w if ch not in ALPHABET_TOKENS}
    )
    char_vocab = SPECIAL_TOKENS + ALPHABET_TOKENS + extra_chars

    pairs: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for triplet in triplets:
        tid = triplet["triplet_id"]
        words = triplet["words"]
        third_word = triplet["third_option"]

        for a, b, c in itertools.permutations(words, 3):
            is_third_target = int(c == third_word)
            sa = word_text_stats(a)
            sb = word_text_stats(b)
            sc = word_text_stats(c)

            record = {
                "id": len(pairs) + 1,
                "triplet_id": tid,
                "i": [a, b],
                "o": [c],
                "target_seq": ["<bos>", *list(c), "<eos>"],
                "target_is_third_option": bool(is_third_target),
            }
            pairs.append(record)

            feature_rows.append(
                {
                    "id": record["id"],
                    "triplet_id": tid,
                    "input_a": a,
                    "input_b": b,
                    "output_c": c,
                    "target_is_third_option": is_third_target,
                    "len_a": sa["length"],
                    "len_b": sb["length"],
                    "len_c": sc["length"],
                    "len_diff_ab": abs(sa["length"] - sb["length"]),
                    "len_mean_ab": round((sa["length"] + sb["length"]) / 2.0, 4),
                    "vowel_ratio_a": sa["vowel_ratio"],
                    "vowel_ratio_b": sb["vowel_ratio"],
                    "vowel_ratio_c": sc["vowel_ratio"],
                    "ascii_mean_a": sa["ascii_mean"],
                    "ascii_mean_b": sa["ascii_mean"],
                    "ascii_mean_c": sc["ascii_mean"],
                    "ascii_std_a": sa["ascii_std"],
                    "ascii_std_b": sa["ascii_std"],
                    "ascii_std_c": sc["ascii_std"],
                    "has_double_a": sa["has_double_letter"],
                    "has_double_b": sb["has_double_letter"],
                    "has_double_c": sc["has_double_letter"],
                    "jaccard_ab": char_jaccard(a, b),
                    "jaccard_ac": char_jaccard(a, c),
                    "jaccard_bc": char_jaccard(b, c),
                    "lev_ab": levenshtein(a, b),
                    "lev_ac": levenshtein(a, c),
                    "lev_bc": levenshtein(b, c),
                }
            )

    word_level_stats = []
    for triplet in triplets:
        for idx, word in enumerate(triplet["words"]):
            row = word_text_stats(word)
            row["triplet_id"] = triplet["triplet_id"]
            row["role"] = "third_option" if idx == 1 else "conventional_option"
            row["is_third_option"] = int(idx == 1)
            word_level_stats.append(row)

    vocab = {
        "max_len": max_len,
        "char_vocab": char_vocab,
        "char_to_id": {ch: idx for idx, ch in enumerate(char_vocab)},
        "word_vocab": all_words,
        "word_to_id": {w: idx for idx, w in enumerate(all_words)},
    }

    return {
        "triplets": triplets,
        "pairs": pairs,
        "vocab": vocab,
        "feature_rows": feature_rows,
        "word_level_stats": word_level_stats,
    }


def write_outputs(bundle: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "train_pairs.json").write_text(
        json.dumps(
            {
                "triplets": bundle["triplets"],
                "pairs": bundle["pairs"],
                "word_level_stats": bundle["word_level_stats"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with (output_dir / "train_pairs.jsonl").open("w", encoding="utf-8") as fp:
        for item in bundle["pairs"]:
            fp.write(json.dumps(item) + "\n")

    (output_dir / "vocab.json").write_text(
        json.dumps(bundle["vocab"], indent=2) + "\n", encoding="utf-8"
    )

    feature_rows = bundle["feature_rows"]
    if feature_rows:
        with (output_dir / "text_features.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fp:
            writer = csv.DictWriter(fp, fieldnames=list(feature_rows[0].keys()))
            writer.writeheader()
            writer.writerows(feature_rows)

    word_stats = bundle["word_level_stats"]
    if word_stats:
        with (output_dir / "word_stats.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fp:
            writer = csv.DictWriter(fp, fieldnames=list(word_stats[0].keys()))
            writer.writeheader()
            writer.writerows(word_stats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build slorp(a, b) -> c training dataset for Colab DL experiments."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("third_options_so_far.yaml"),
        help="Path to input YAML file containing triplets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory to write generated training sets and feature tables.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=14,
        help="Maximum character length per input/output token.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input YAML not found: {args.input}")

    triplets = parse_triplets_yaml(args.input)
    if not triplets:
        raise ValueError(f"No valid 3-element triplets found in {args.input}")

    bundle = build_datasets(triplets, max_len=args.max_len)
    write_outputs(bundle, args.output_dir)

    print(
        f"Created training dataset in '{args.output_dir}' "
        f"({len(triplets)} triplets -> {len(bundle['pairs'])} ordered pairs, "
        f"{len(bundle['vocab']['word_vocab'])} words, "
        f"{len(bundle['vocab']['char_vocab'])} char tokens)."
    )


if __name__ == "__main__":
    main()
