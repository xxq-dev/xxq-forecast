# xxq-forecast

Training, tracing, simulation, and iterative scaling pipeline for `xxq`'s MoE expert forecaster (`XXQF1 v2` and `v3`). Code only; traces, checkpoints, and venv live outside git (e.g. `../xxq-forecast-work`).

## Prerequisites

- Built `xxq-engine` in `../xxq/build/xxq-engine`
- Model checkpoint (`Qwen4-35B-A3B-EXL3-v3-24GB`)
- `nvcc` (CUDA toolkit) and Python 3.10+ with NumPy

## Quick start

```bash
# Run full resumable data-gathering -> train -> simulate -> plateau loop
python3 pipeline.py \
  --xxq-dir ../xxq \
  --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB \
  --work-dir ../xxq-forecast-work \
  --rounds 4 \
  --use-route        # XXQF1 v3 (route co-occurrence features) instead of v2
```

Serve with the best exported model:

```bash
../xxq/xxq serve --model ~/models/Qwen4-35B-A3B-EXL3-v3-24GB \
  --forecaster ../xxq-forecast-work/models/best.xxqf1
```

## Layout

- `prompts.py` — 96 train (4 rounds × 24), 16 val, 8 triple-blind test prompts across 8 domains (strictly disjoint)
- `collect_traces.py` — resumable `XXQTRC1` collector (mixed `mtp=1` greedy + sampled `m=1`, short + medium contexts, quality audit)
- `trace_io.py` — streamed `XXQTRC1` reader, `XXQF1 v2/v3` I/O, and NumPy parity reference
- `train_forecaster.cu` — native CUDA trainer (multi-trace input, zero PyTorch deps, `--init` two-stage fine-tuning, `--use-route` v3 features)
- `sim_cache.py` — 3-tier cache simulator matching `xxq` (`VRAM` forecast + `RAM` LFU-32 LRU-tail) at `200K / 300K / 512K`
- `pipeline.py` — orchestrates multi-round collection, Stage 1 pretrain + Stage 2 replay fine-tune, sim evaluation, and plateau stop
- `eval_accuracy.py` — held-out BCE/AUC/top-k and future-capture evaluation on an `XXQTRC1` trace

## v4 capacity fine-tune

`train_forecaster.cu --init` now supports widening `--embed-dim` / `--width` by copying the
overlapping tensor prefix and zero-initializing new columns, so a converged model can be
continued with a higher-rank context/route embedding without discarding its weights.
Fine-tuning v3_r1 with `--embed-dim 256 --width 64` for 800 steps and then continuing 1200
steps at the original D=64/W=64 width (lr 2.5e-4, `--use-route`) is the best validated
configuration: validation weighted BCE `0.10110` vs `0.10145` (v3_r1), R1 top-8 recall
`0.4988` vs `0.4953`, capture@512/1024 `0.5235 / 0.6978` vs `0.5213 / 0.6957`; held-out test
weighted BCE `0.10129` vs `0.10183`, capture `0.5235 / 0.6895` vs `0.5203 / 0.6866`; ~3.5 ms
CPU/window. Further capacity (D=512, W=128), router-weight features (`--use-rw`), per-layer
MLPs and per-pair linear heads did not improve held-out accuracy at matched training budget;
the remaining gap is dominated by inherent uncertainty of future-token routing, not width.
