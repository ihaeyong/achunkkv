#!/usr/bin/env bash
# Download the LongBench test sets (THUDM/LongBench on the Hugging Face Hub) into data/LongBench/<task>.jsonl.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/LongBench data/_longbench_zip
wget -c -O data/_longbench_zip/data.zip https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip
unzip -o -q data/_longbench_zip/data.zip -d data/_longbench_zip
find data/_longbench_zip -name '*.jsonl' -exec mv {} data/LongBench/ \;
rm -rf data/_longbench_zip
ls data/LongBench | wc -l | xargs echo "LongBench files:"
