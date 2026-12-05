#!/usr/bin/env bash
# Download SummEval (Fabbri et al., 2021; MIT license) into data/raw/ (gitignored).
#  - model_annotations.aligned.jsonl: official SummEval human annotations
#    (1,600 summaries = 100 CNN/DailyMail articles x 16 systems, 3 expert + 5 crowd ratings).
#  - summeval_mteb.parquet: the same 100 source articles with their summaries (mteb/summeval, MIT),
#    used only to attach the source text that the official file omits.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
curl -fL -o data/raw/model_annotations.aligned.jsonl \
  https://storage.googleapis.com/sfr-summarization-repo-research/model_annotations.aligned.jsonl
curl -fL -o data/raw/summeval_mteb.parquet \
  https://huggingface.co/datasets/mteb/summeval/resolve/main/data/test-00000-of-00001-35901af5f6649399.parquet
ls -l data/raw
