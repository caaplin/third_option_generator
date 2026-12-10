# Third Option Inventer

> **The pordest website in town**

A small character-level Deep Neural Network experiment and zero-dependency browser inference web app that learns the symmetric completion function `slorp(a, b) -> c` from [third_options_so_far.yaml](third_options_so_far.yaml).

## Architecture

1. **Dataset Generation ([scripts/create_training_set.py](scripts/create_training_set.py))**
   - Expands each 3-word triplet (`[a, third, b]`) into all 6 ordered supervised pairs `(i: [x, y], o: [z])` (`24` pairs across the 4 initial triplets) with `<bos>` / `<eos>` character target sequences and full `a-z` character vocabulary.
   - Computes tabular orthographic/phonotactic features (`data/text_features.csv`, `data/word_stats.csv`) for correlation analysis.

2. **Colab-Only Char-Level Rule-Learning Generative AI (`v3`) ([scripts/colab_train.py](scripts/colab_train.py))**
   - Designed to run **exclusively on Google Colab** via [scripts/run_in_colab.sh](scripts/run_in_colab.sh) (no local training/testing).
   - Trains `SlorpCharGenV3` on matching triplet completions AND unmatching pairs (cross-triplet pairs, near-miss substrings like `old` vs `cold`, and synthetic `a-z` words).
   - Explicitly penalizes generating already-known words on unmatching pairs (`log P(w_k | a, b) <= -6.0`) while optimizing differentiable Gumbel-Softmax rules (`vowel_ratio ~ 0.27`, input-scaled length, CV rhythm without `3+` vowel/consonant runs, and cross-pair diversity).
   - Exports weights and `__metadata__` (`format: slorp-char-gen-v3`) into `model/third_option_model.safetensors`.

3. **Zero-Dependency Browser Inference & Minimal UI ([inference.js](inference.js), [app.js](app.js), [index.html](index.html), [styles.css](styles.css))**
   - Pure ES-module `.safetensors` binary parser and autoregressive `GRUCell` + temperature/top-k sampling forward pass with zero external libraries.
   - Light-mode centered UI with a subtle green glow: two input boxes in the middle and the generated 3rd option directly below.

## Colab Experiment 1 Results

Executed on Google Colab via `scripts/run_in_colab.sh`:

- **Model**: `SlorpCharNet` (`141,656` parameters, exported to [model/third_option_model.safetensors](model/third_option_model.safetensors), `569,648` bytes).
- **Overfitting verification**: Reached `loss = 7.9e-05` at epoch `42` with `100%` word accuracy and `100%` character-sequence accuracy across all `24` `slorp(a, b) -> c` pairs.
- **Data science correlation findings** ([data/ds_correlation_report.json](data/ds_correlation_report.json)):
  - Third options (`pord`, `gwipping`, `bonk`, `sicnorp`) show lower `vowel_ratio` (`r = -0.6207`, clustering tightly at `0.25–0.2857` vs `0.4098` mean for conventional options), higher `consonant_count` (`r = +0.5734`, mean `4.25` vs `2.75`), and equal or greater length relative to their conventional pair mean.
- **Browser JS inference**: [inference.js](inference.js) reproduces `24/24` exact word and character-decoded predictions directly from `model/third_option_model.safetensors` with zero dependencies.

## Live Site

- GitHub Pages: `https://caaplin.github.io/third_option_generator/`

## Running on Google Colab

Authenticate `colab` CLI (`oauth2` or `adc`), then run:

```bash
./scripts/run_in_colab.sh
```

This uploads the YAML and training scripts to a Colab VM, executes `scripts/colab_train.py`, and downloads `model/third_option_model.safetensors` and `data/` reports locally.
