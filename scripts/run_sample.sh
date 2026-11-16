#!/usr/bin/env bash
# Sample run: Lookahead-SnapKV and AChunkKV on Llama-3.2-3B-Instruct, first N examples of one LongBench task
# (default: 5 examples of qasper, cache budget 128), then LongBench scoring of both runs.
# usage: bash scripts/run_sample.sh            (env: MODEL, DATASET, N, CAP, SAVE_DIR)
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # single GPU (tested setup)
MODEL=${MODEL:-meta-llama/Llama-3.2-3B-Instruct}
DATASET=${DATASET:-qasper}
N=${N:-5}
CAP=${CAP:-128}
SAVE_DIR=${SAVE_DIR:-results_sample}
[ -f "data/LongBench/${DATASET}.jsonl" ] || bash scripts/download_longbench.sh

COMMON="--model_path $MODEL --max_capacity_prompts $CAP --lookahead_max_capacity_prompts $CAP
  --attn_implementation flash_attention_2 --use_cache True --max_lookahead_size 8 --lookahead_window_size 32
  --stage2_window_size 8 --use_chat_template --datasets $DATASET --max_num_examples $N --sample_method topk
  --save_dir $SAVE_DIR"

# Lookahead-SnapKV: Stage-1 SnapKV, 8-token pseudo-response, Stage-2 SnapKV
python run_longbench_LAQ.py --method LAQ $COMMON --lookahead_method snapkv --overlap_threshold 0.85 \
    --exp_name sample_LookaheadSnapKV_

# AChunkKV: shared seed-grow selection with the coverage budget (rho 0.85)
python run_longbench_LAQ.py --method laqtree $COMMON --lookahead_method adaptivechunkkv --overlap_threshold 1.0 \
    --pyramid_beta 3 --pyramid_beta_final 1 --graph_method seedgrow_v2 --grow_tau 0.7 --grow_max_width 64 \
    --grow_floor_mult 1.0 --sg_agg max --sg_probe_b 64 --sg_adaptive_budget --sg_cover_rho 0.85 --deterministic \
    --exp_name sample_AChunkKV_

echo "predictions: $SAVE_DIR/sample_*/$DATASET/{LAQ,laqtree}.json; scores are printed above"
