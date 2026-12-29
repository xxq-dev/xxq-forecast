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
