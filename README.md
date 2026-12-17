# AChunkKV

## [Adaptive ChunkKV: Input-Dependent Chunk Selection and Budgeting for KV Cache Eviction](https://accesson.kr/kjai/v.14/4/81/60630)

Core code of **AChunkKV** and of the **Lookahead-SnapKV** baseline for KV-cache compression of Llama-3 models,
with LongBench generation and scoring.

Both methods run the same pipeline inside the first forward pass:

1. full prefill of the prompt;
2. **Stage-1 compression** of the KV cache, scored by the last 32 prompt queries;
3. **pseudo-response**: up to 8 tokens decoded greedily on the Stage-1 cache;
4. **Stage-2 selection** of the final cache, scored by the last 8 prompt queries and the pseudo-response queries
   (when the pseudo-response stops at EOS after k < 8 tokens, Lookahead-SnapKV uses 8 + k queries and AChunkKV the
   last 16 positions);
5. ordinary decoding on the selected cache.

| Method | `--method` | Token selection |
|---|---|---|
| Lookahead-SnapKV | `LAQ` | per-head SnapKV top-k of the pooled attention scores (kernel 7) in both stages; the final cache holds `cap` tokens per head |
| AChunkKV | `laqtree` | one position set shared by all heads: seed-and-grow over the cross-head maximum of the pooled scores (kernel 3, growth threshold `--grow_tau`, maximal span `--grow_max_width`). With `--sg_adaptive_budget`, Stage-1 computes B_eff, the smallest number of top tokens whose score mass (cross-head maximum of the window-32 scores) reaches `--sg_cover_rho`, capped at `cap - 32`; Stage-2 keeps min(B_eff, cap - 8) seed-grown tokens plus the 8 most recent tokens, so the final cache holds at most `cap - 24` tokens (104 at cap 128) |

## Layout

```
run_longbench_LAQ.py        LongBench driver: prompts, generation, predictions, scoring
eval_longbench.py           LongBench scoring (also usable stand-alone on a finished run)
metrics.py                  LongBench metrics
pyramidkv/
  monkeypatch.py            installs the patched Llama forward passes for LAQ / laqtree
  llama_model.py            patched Llama forward: prefill -> Stage-1 -> pseudo-response -> Stage-2 -> decode
  pyramidkv_utils.py        SnapKV cluster, AdaptiveChunkKVCluster (Stage-1 of AChunkKV), LAQ caches
  kv_cache_tree.py          Stage-2 of AChunkKV (seed-grow selection, coverage budget)
scripts/
  run_sample.sh             both methods on the first 5 examples of one task
  run_longbench.sh          one method on the 16 English LongBench tasks
  download_longbench.sh     LongBench test sets -> data/LongBench/<task>.jsonl
```

## Installation

```bash
conda create -n achunkkv python=3.10 -y && conda activate achunkkv
pip install -r requirements.txt
pip install flash-attn==2.6.3 --no-build-isolation
huggingface-cli login        # meta-llama/Llama-3.2-3B-Instruct is a gated model
```

Tested on one NVIDIA A100 80GB with CUDA 12.4 and `transformers==4.44.2`. Only Llama-family models are supported.
The scripts use one GPU (`CUDA_VISIBLE_DEVICES`, default 0).

## Sample run

```bash
bash scripts/run_sample.sh
```

The script downloads LongBench if `data/LongBench/` is missing, runs Lookahead-SnapKV and AChunkKV on the first
5 examples of `qasper` at cache budget 128, and prints the LongBench score of each run. Expected scores
(Llama-3.2-3B-Instruct, A100):

| Task (5 examples) | Lookahead-SnapKV | AChunkKV |
|---|---|---|
| `qasper` (default) | 26.74 | 28.86 |
| `trec` (`DATASET=trec`) | 80.00 | 80.00 |

Environment variables `MODEL`, `DATASET`, `N`, `CAP` and `SAVE_DIR` change the defaults, e.g.
`DATASET=hotpotqa N=20 CAP=512 bash scripts/run_sample.sh`. Predictions are written to
`results_sample/sample_<method>_<settings>/<task>/<LAQ|laqtree>.json` (one JSON line per example, field `pred`), and
the task score to `metrics.json` in the same folder.

## Full LongBench

```bash
bash scripts/run_longbench.sh lookahead-snapkv 128
bash scripts/run_longbench.sh achunkkv 128
```

Each run covers the 16 English tasks (3,750 examples). The Llama-3 chat template is applied to every task except
the few-shot and code tasks (`trec`, `triviaqa`, `samsum`, `lcc`, `repobench-p`). Each task score is written to
`<run directory>/<task>/metrics.json`, and the average over tasks is printed at the end. A finished run can be
re-scored with

```bash
python eval_longbench.py --results_dir results/<run directory> --method laqtree   # or LAQ
```

## Main options of `run_longbench_LAQ.py`

| Option | Meaning |
|---|---|
| `--method LAQ` / `laqtree` | Lookahead-SnapKV / AChunkKV |
| `--max_capacity_prompts`, `--lookahead_max_capacity_prompts` | cache budget (cap) of Stage-2 and Stage-1 |
| `--lookahead_window_size 32`, `--stage2_window_size 8` | prompt queries that score Stage-1 and Stage-2 (`--stage2_window_size` must be at most 16: the Stage-1 cache keeps the last 16 prompt queries) |
| `--max_lookahead_size 8` | pseudo-response length |
| `--lookahead_method adaptivechunkkv --graph_method seedgrow_v2` | AChunkKV Stage-1 / Stage-2 selection |
| `--grow_tau`, `--grow_max_width`, `--grow_floor_mult` | AChunkKV seed-grow threshold, maximal span, floor |
| `--sg_adaptive_budget`, `--sg_cover_rho` | AChunkKV coverage budget and its coverage fraction |
| `--use_chat_template` | wrap prompts in the model chat template |
| `--max_num_examples N --sample_method topk` | first N examples of each task |
| `--deterministic` | deterministic PyTorch / cuBLAS kernels (sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`) |
| `--exp_name` | prefix of the run directory name |
| `--wandb` | log to Weights & Biases (off by default) |

The driver sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless the variable is already set. The other
options of the driver belong to research variants and are not supported in this release.


## Citation

```bibtex
@article{achunkkv,
  author  = {Kang, Haeyong},
  title   = {Adaptive ChunkKV: Input-Dependent Chunk Selection and Budgeting for KV Cache Eviction},
  journal = {Korean Journal of Artificial Intelligence},
  year    = {2026},
  volume  = {14},
  number  = {4},
  pages   = {81--92},
  issn    = {2508-7894},
  doi     = {10.24225/kjai.2026.14.4.81},
  url     = {https://doi.org/10.24225/kjai.2026.14.4.81}
}
```

## License and acknowledgements

MIT (see `LICENSE`). The pipeline builds on the Lookahead Q-Cache (LAQ) code base and on the SnapKV / PyramidKV
implementations of KVCache-Factory; prompts, data and metrics come from LongBench; the patched forward passes
adapt Hugging Face Transformers. See `THIRD_PARTY_NOTICES.md`.
