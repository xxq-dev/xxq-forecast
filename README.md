# xxq-forecast

Training, tracing, simulation, and evaluation code for `xxq`'s MoE expert forecaster
(`XXQF1 v2/v3`, target Qwen4-35B-A3B: 40 layers × 256 experts, hidden 2048, top-8).
Code only; traces, checkpoints, and the Python environment live outside git.

## Published artifacts

- [Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER](https://huggingface.co/shashankx86/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER): `qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1` — recommended for GSQ-RCO IQ3_XXS.
- [Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER](https://huggingface.co/shashankx86/Qwen4-35B-A3B-EXL3-v3-24GB-FORECASTER): `qwen4-35b-a3b-exl3-v3-24gb-forecaster-v1.xxqf1` — recommended for EXL3-v3-24GB.
- [Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET](https://huggingface.co/datasets/shashankx86/Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET): original EXL3-v3 traces plus expanded GSQ-RCO traces with train/validation/test splits and per-file metadata.

Both models share the Qwen4-35B-A3B geometry and load on any supported Qwen4-35B-A3B quant
(GGUF or EXL3 v3); accuracy is validated on the quant whose traces trained each model.

## Prerequisites

- Built `xxq-engine` in `../xxq/build/xxq-engine`
- Qwen4-35B-A3B checkpoint (GSQ-RCO GGUF or EXL3 v3)
- `nvcc` (CUDA toolkit) and Python 3.10+ with NumPy

## Build

```bash
nvcc -O3 -std=c++20 -arch=native train_forecaster.cu -o ../xxq-forecast-work/build/train-forecaster
```

`train_forecaster.cu` is the streaming, OOM-safe trainer. It loads one trace at a time in two
passes (rank scan + device upload), keeps host peak memory near one trace instead of duplicating
the whole corpus, skips the unused router-weight array when `--use-rw` is off, and accepts
`--init`, `--weights`, `--steps`, `--streams`, `--decide-every`, `--lr`, `--eval-every`,
`--range-weights`, `--use-route`, `--use-rw`, `--embed-dim`, and `--width`.

## Reproducing the published GSQ-RCO model

The released checkpoint was warm-started from a prior checkpoint and fine-tuned with 3 prefill
traces, 5 original decode traces, and 9 extra `mtp=0` decode traces. Exact reproduction requires
the released model's starting checkpoint via `--init`; training the same setup from scratch is
possible but may not match the published weights.

Download the trace dataset, then map public files by role:

```bash
D=../Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET
./build/train-forecaster \
  --train \
    pf2:$D/data/prefill/prefill_train_original.xxqtrc:2 \
    pfn1:$D/data/prefill/prefill_train_extra_s1337.xxqtrc:2 \
    pfn2:$D/data/prefill/prefill_train_extra_s2027.xxqtrc:2 \
    r0:$D/data/decode/train/decode_train_round0.xxqtrc:1 \
    r1:$D/data/decode/train/decode_train_round1.xxqtrc:1 \
    r2:$D/data/decode/train/decode_train_round2.xxqtrc:1 \
    r3:$D/data/decode/train/decode_train_round3.xxqtrc:1 \
    leg:$D/data/decode/train/decode_train_legacy.xxqtrc:1 \
    x0:$D/data/decode/train/decode_train_extra_round0.xxqtrc:1 \
    x1:$D/data/decode/train/decode_train_extra_round1.xxqtrc:1 \
    x2:$D/data/decode/train/decode_train_extra_round2.xxqtrc:1 \
    x4:$D/data/decode/train/decode_train_extra_round4.xxqtrc:1 \
    x5:$D/data/decode/train/decode_train_extra_round5.xxqtrc:1 \
    x6:$D/data/decode/train/decode_train_extra_round6.xxqtrc:1 \
    x8:$D/data/decode/train/decode_train_extra_round8.xxqtrc:1 \
    x9:$D/data/decode/train/decode_train_extra_round9.xxqtrc:1 \
    x10:$D/data/decode/train/decode_train_extra_round10.xxqtrc:1 \
  --weights 0.05,0.05,0.05,0.07,0.07,0.07,0.07,0.07,0.055556,0.055556,0.055556,0.055556,0.055556,0.055556,0.055556,0.055556,0.055556 \
  --val $D/data/decode/val/decode_val_original.xxqtrc \
  --init /path/to/starting-checkpoint.xxqf1 \
  --out qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1 \
  --steps 4500 --streams 16 --decide-every 1 --eval-every 250 --lr 1.0e-4 \
  --range-weights 1.0,1.0,1.0,0.5 --use-route
```

Extra decode rounds 3 and 7 are held out as `decode_val_extra_round3.xxqtrc` and
`decode_val_extra_round7.xxqtrc`; `decode_test_original.xxqtrc` is the triple-blind test trace.

## Data collection

```bash
# Extra mtp0 decode traces (24 generated prompts × 768 tokens, rows=1)
python3 collect_extra.py --xxq-dir ../xxq --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --round 0 --max-new 768 --out ../xxq-forecast-work/traces/extra_round0.xxqtrc

# Prefill trace chunks (480k target, 8192 chunk)
python3 collect_traces.py --mode prefill --xxq-dir ../xxq --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --out ../xxq-forecast-work/traces/prefill_extra_s1337.xxqtrc --prefill-tokens 480000 \
  --chunk-size 8192 --seed 1337
```

## Evaluation

```bash
python3 eval_accuracy.py \
  --trace ../Qwen4-35B-A3B-GSQ-RCO-FORECASTER-DATASET/data/decode/val/decode_val_original.xxqtrc \
  --model ../Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1 \
  --exact-val --auc-step 16
```

Published GSQ-RCO model metrics: original EXL3-v3 val wBCE `0.099935`, Top-8 `0.508936`,
Top-16 `0.698951`, FC@512/1024 `0.529235/0.703537`; GSQ-RCO extra-val round 3 / round 7 Top-8
`0.543011/0.548327`; triple-blind test wBCE `0.099791`, Top-8 `0.511448`, Top-16 `0.696150`,
FC@512/1024 `0.531513/0.698571`.

## Layout

- `prompts.py` — 96 train (4 rounds × 24), 16 val, 8 triple-blind test prompts across 8 domains
- `collect_traces.py` — resumable `XXQTRC1` collector (prefill, decode-round, decode-val,
  decode-test; quality audit; explicit `--trace`/`--trace-prefill` engine flags)
- `collect_extra.py` — generated multi-domain context-prompt decode collector (`mtp=0`, rows=1)
  for expanded-data rounds; writes prompt metadata `.prompts.json`
- `trace_io.py` — streamed `XXQTRC1` reader, `XXQF1 v2/v3` I/O, and NumPy parity reference
- `train_forecaster.cu` — native CUDA streaming trainer (multi-trace input, zero PyTorch deps,
  `--init` continuation/widening, `--use-route` v3 features, OOM-safe one-trace-at-a-time upload)
- `sim_cache.py` — 3-tier cache simulator matching `xxq` (`VRAM` forecast + `RAM` LFU-32 LRU-tail)
- `pipeline.py` — multi-round prefill/decode collection + train/sim plateau pipeline
- `eval_accuracy.py` — held-out BCE/AUC/top-k and future-capture evaluation on an `XXQTRC1` trace

## Notes

The forecaster is target-specific to Qwen4-35B-A3B geometry (40 × 256 × 2048, top-8). It loads
on both GGUF and EXL3 builds with that geometry; validate or fine-tune it for materially different
quantizations. Router-weight features (`--use-rw`), per-layer/fiLM/topic capacity variants,
listwise ranking loss, and next-token-embedding sidecars did not improve held-out accuracy and
remain off by default. Remaining error is dominated by future-token sampling uncertainty.
