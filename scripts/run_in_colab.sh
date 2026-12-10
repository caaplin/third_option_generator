#!/usr/bin/env bash
set -euo pipefail

# Runs dataset generation, data science correlation analysis, and Experiment 1
# overfitting DNN training remotely on Google Colab (no local ML execution).

SESSION_NAME="${COLAB_SESSION:-third-option-exp1}"
COLAB_BIN="${COLAB_BIN:-colab}"
AUTH_MODE="${COLAB_AUTH:-oauth2}"

"$COLAB_BIN" --auth="$AUTH_MODE" new -s "$SESSION_NAME"
trap '"$COLAB_BIN" --auth="$AUTH_MODE" stop -s "$SESSION_NAME" || true' EXIT

"$COLAB_BIN" --auth="$AUTH_MODE" exec -s "$SESSION_NAME" <<< "import os; os.makedirs('/content/scripts', exist_ok=True)"
"$COLAB_BIN" --auth="$AUTH_MODE" upload -s "$SESSION_NAME" third_options_so_far.yaml /content/third_options_so_far.yaml
"$COLAB_BIN" --auth="$AUTH_MODE" upload -s "$SESSION_NAME" scripts/create_training_set.py /content/scripts/create_training_set.py
"$COLAB_BIN" --auth="$AUTH_MODE" upload -s "$SESSION_NAME" scripts/colab_train.py /content/scripts/colab_train.py

"$COLAB_BIN" --auth="$AUTH_MODE" exec -s "$SESSION_NAME" -f scripts/colab_train.py

mkdir -p model data
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/model/third_option_model.safetensors model/third_option_model.safetensors
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/data/ds_correlation_report.json data/ds_correlation_report.json
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/data/training_metrics.json data/training_metrics.json
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/data/train_pairs.json data/train_pairs.json
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/data/text_features.csv data/text_features.csv
"$COLAB_BIN" --auth="$AUTH_MODE" download -s "$SESSION_NAME" /content/data/word_stats.csv data/word_stats.csv

echo "Colab run complete. Downloaded model/third_option_model.safetensors and data/ artifacts."
