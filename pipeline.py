#!/usr/bin/env python3
"""Iterative multi-round pipeline: collect -> pretrain -> fine-tune -> simulate -> plateau check."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], capture: bool = False) -> str:
    print(">", " ".join(cmd), flush=True)
    if capture:
        p = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout, end="", flush=True)
        return p.stdout
    subprocess.run(cmd, check=True)
    return ""


def parse_best(out: str) -> tuple[float, list[float]]:
    m = re.search(r"best val=([\d.]+) R=\[([\d.,\s]+)\]", out)
    if not m:
        raise RuntimeError("could not parse best val from trainer output")
    return float(m.group(1)), [float(x) for x in m.group(2).split(",")]


def eval_sim(py: str, val_tr: Path, rank_tr: Path, model: Path) -> dict:
    out = run([py, str(ROOT / "sim_cache.py"), "--val", str(val_tr), "--train-rank", str(rank_tr),
               "--model", str(model), "--contexts", "200k,300k,512k", "--no-oracle"], capture=True)
    res = {}
    ctx = None
    for ln in out.splitlines():
        m = re.match(r"=== (\w+) ", ln)
        if m:
            ctx = m.group(1)
        elif ctx and ln.startswith("forecast_evict"):
            toks = ln.split()
            res[ctx] = dict(vram=float(toks[1].rstrip("%")), ram=float(toks[2].rstrip("%")),
                            disk=float(toks[3].rstrip("%")), vmiss=float(toks[4]), prom=float(toks[6]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xxq-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--python", default="")
    ap.add_argument("--rounds", type=int, default=4, help="decode training rounds (1..4)")
    ap.add_argument("--prefill-tokens", type=int, default=480000)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--steps-pt", type=int, default=3500)
    ap.add_argument("--steps-ft", type=int, default=4500)
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--min-gain", type=float, default=0.00025, help="stop if val BCE improves less than this")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--use-route", action="store_true",
                    help="train XXQF1 v3 with route co-occurrence features")
    args = ap.parse_args()

    work = Path(args.work_dir).resolve()
    traces = work / "traces"
    models = work / "models"
    build = work / "build"
    for d in (traces, models, build):
        d.mkdir(parents=True, exist_ok=True)
    py = args.python or str(work / "venv" / "bin" / "python")
    if not Path(py).is_file():
        py = sys.executable

    trainer = build / "train-forecaster"
    nvcc = shutil.which("nvcc") or "/opt/cuda/bin/nvcc"
    run([nvcc, "-O3", "-std=c++20", "-arch=native", str(ROOT / "train_forecaster.cu"), "-o", str(trainer)])

    pf_tr = traces / "prefill_train_v2.xxqtrc"
    val_tr = traces / "decode_val_v2.xxqtrc"
    test_tr = traces / "decode_test_v2.xxqtrc"

    if not args.skip_collect:
        run([py, str(ROOT / "collect_traces.py"), "--mode", "prefill", "--xxq-dir", args.xxq_dir,
             "--model", args.model, "--out", str(pf_tr), "--prefill-tokens", str(args.prefill_tokens)])
        run([py, str(ROOT / "collect_traces.py"), "--mode", "decode-val", "--xxq-dir", args.xxq_dir,
             "--model", args.model, "--out", str(val_tr), "--max-new", str(args.max_new)])
        run([py, str(ROOT / "collect_traces.py"), "--mode", "decode-test", "--xxq-dir", args.xxq_dir,
             "--model", args.model, "--out", str(test_tr), "--max-new", str(args.max_new)])

    # Stage 1 pretrain once on expanded multi-repo prefill corpus.
    ver = "v3" if args.use_route else "v2"
    route_flag = ["--use-route"] if args.use_route else []
    stage1 = models / f"{ver}_stage1.xxqf1"
    if not stage1.is_file():
        out = run([
            str(trainer), "--train", f"pf:{pf_tr}:2", "--val", str(val_tr), "--out", str(stage1),
            "--steps", str(args.steps_pt), "--streams", str(args.streams), "--eval-every", "500",
            "--lr", "1.5e-3", "--range-weights", "1.0,1.0,1.0,0.5", *route_flag,
        ], capture=True)
        bv, br = parse_best(out)
        print(f"[stage1] best val={bv:.5f} R={br}", flush=True)

    hist_p = work / "history.jsonl"
    best_val = float("inf")
    prev_val = None
    round_files: list[Path] = []
    for r in range(min(args.rounds, 4)):
        rf = traces / f"decode_round{r}.xxqtrc"
        if not args.skip_collect:
            run([py, str(ROOT / "collect_traces.py"), "--mode", "decode-round", "--round", str(r),
                 "--xxq-dir", args.xxq_dir, "--model", args.model, "--out", str(rf), "--max-new", str(args.max_new)])
        if not rf.is_file():
            raise SystemExit(f"missing round trace {rf}")
        round_files.append(rf)

        # Include previous v1 decode_train if present so zero prior data is wasted.
        train_specs = [f"r{i}:{p}:1" for i, p in enumerate(round_files)]
        legacy = traces / "decode_train.xxqtrc"
        if legacy.is_file():
            train_specs.append(f"leg:{legacy}:1")
        n_dec = len(train_specs)
        train_specs.append(f"pf:{pf_tr}:2")
        dec_w = 0.85 / n_dec
        weights = ",".join([f"{dec_w:.5f}"] * n_dec + ["0.15"])

        out_m = models / f"{ver}_r{r}.xxqf1"
        steps_r = args.steps_ft + r * 500
        out = run([
            str(trainer), "--train", *train_specs, "--weights", weights,
            "--val", str(val_tr), "--init", str(stage1), "--out", str(out_m),
            "--steps", str(steps_r), "--streams", str(args.streams), "--eval-every", "500",
            "--lr", "6e-4", "--range-weights", "1.0,1.0,1.0,0.5", *route_flag,
        ], capture=True)
        bv, br = parse_best(out)
        sim_v = eval_sim(py, val_tr, round_files[0], out_m)
        rec = dict(round=r, n_dec_traces=n_dec, steps=steps_r, val_bce=bv, R=br, sim_val=sim_v, model=str(out_m))
        with open(hist_p, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[round {r}] val={bv:.5f} R={br} sim512={sim_v.get('512k')}", flush=True)
        if bv < best_val:
            best_val = bv
            shutil.copy2(out_m, models / "best.xxqf1")
        if prev_val is not None and (prev_val - bv) < args.min_gain:
            print(f"[plateau] gain {prev_val - bv:.5f} < {args.min_gain:.5f}; stopping rounds.", flush=True)
            break
        prev_val = bv

    # Final triple-blind evaluation on decode_test_v2.xxqtrc (never used for selection).
    best_m = models / "best.xxqf1"
    if best_m.is_file() and test_tr.is_file():
        print("=== TRIPLE-BLIND TEST SIM ===", flush=True)
        test_sim = eval_sim(py, test_tr, round_files[0], best_m)
        print(json.dumps(test_sim, indent=2), flush=True)


if __name__ == "__main__":
    main()
