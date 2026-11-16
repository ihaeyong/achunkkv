#!/usr/bin/env bash
# Full LongBench (16 English tasks) for one method and one cache budget.
# usage: bash scripts/run_longbench.sh <lookahead-snapkv|achunkkv> [CAP=128]   (env: MODEL, SAVE_DIR)
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # single GPU (tested setup)
METHOD=${1:?usage: run_longbench.sh <lookahead-snapkv|achunkkv> [CAP]}
CAP=${2:-128}
MODEL=${MODEL:-meta-llama/Llama-3.2-3B-Instruct}
SAVE_DIR=${SAVE_DIR:-results}
DATASETS="narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news trec triviaqa
  samsum passage_count passage_retrieval_en lcc repobench-p"
[ -f data/LongBench/qasper.jsonl ] || bash scripts/download_longbench.sh

COMMON="--model_path $MODEL --max_capacity_prompts $CAP --lookahead_max_capacity_prompts $CAP
  --attn_implementation flash_attention_2 --use_cache True --max_lookahead_size 8 --lookahead_window_size 32
  --stage2_window_size 8 --use_chat_template --datasets $DATASETS --save_dir $SAVE_DIR"

case $METHOD in
  lookahead-snapkv)
    python run_longbench_LAQ.py --method LAQ $COMMON --lookahead_method snapkv --overlap_threshold 0.85 \
        --exp_name LookaheadSnapKV_ ;;
  achunkkv)
    python run_longbench_LAQ.py --method laqtree $COMMON --lookahead_method adaptivechunkkv --overlap_threshold 1.0 \
        --pyramid_beta 3 --pyramid_beta_final 1 --graph_method seedgrow_v2 --grow_tau 0.7 --grow_max_width 64 \
        --grow_floor_mult 1.0 --sg_agg max --sg_probe_b 64 --sg_adaptive_budget --sg_cover_rho 0.85 --deterministic \
        --exp_name AChunkKV_ ;;
  *) echo "unknown method $METHOD (lookahead-snapkv | achunkkv)"; exit 1 ;;
esac
