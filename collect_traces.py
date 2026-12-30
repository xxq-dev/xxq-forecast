#!/usr/bin/env python3
"""Resumable XXQTRC1 trace collector with built-in quality checks.

Modes:
  prefill       : multi-repo causal tokens (code, CUDA, Python, docs, structured configs)
  decode-round  : balanced 24-prompt round (8 domains x 3 prompts, --round 0..3)
  decode-val    : 16 strictly unseen validation prompts (8 domains x 2)
  decode-test   : 8 strictly unseen triple-blind test prompts (8 domains x 1)
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

from prompts import TEST_PROMPTS, TRAIN_PROMPTS, VAL_PROMPTS


def load_tokenizer(xxq_dir: Path):
    sys.path.insert(0, str(xxq_dir / "server" / "tools"))
    from strata_tokenizer import Tokenizer

    tok_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "xxq" / "tokenizer"
    if not (tok_dir / "vocab.json").is_file():
        raise SystemExit(f"Tokenizer cache missing at {tok_dir}; run xxq serve once first.")
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for t_str, idx in vocab.items():
        tokens[int(idx)] = t_str
    merges_p = tok_dir / "merges.txt"
    merges = [m for m in merges_p.read_text(encoding="utf-8").split("\n") if m] if merges_p.is_file() else []
    types_p = tok_dir / "token_type.json"
    types = json.loads(types_p.read_text(encoding="utf-8")) if types_p.is_file() else None
    cfg_p = tok_dir / "tokenizer.json"
    tcfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    return Tokenizer(
        tokens, merges, types, tcfg.get("pre") or "qwen35",
        tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"),
    )


def chat_ids(tok, prompt: str, ctx_prefix: str = "") -> list[int]:
    body = f"Context excerpt:\n```\n{ctx_prefix}\n```\n\nTask:\n{prompt}" if ctx_prefix else prompt
    return tok.encode(f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n", parse_special=True)


def collect_files(dirs: list[Path], exts: set[str], max_bytes: int, rng: random.Random, skip_lic: bool = False) -> list[Path]:
    files = []
    skip_dirs = {".git", "__pycache__", "build", "dist", "node_modules", "venv", ".venv"}
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if any(part in skip_dirs for part in p.parts):
                continue
            if skip_lic and any(x in p.name.lower() for x in ("license", "copying", "gpl", "copyright", "changelog")):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 512 <= sz <= 250_000:
                files.append(p)
    rng.shuffle(files)
    picked, total = [], 0
    for p in files:
        if total >= max_bytes:
            break
        try:
            total += p.stat().st_size
        except OSError:
            continue
        picked.append(p)
    return picked


def build_prefill_chunks(tok, xxq_dir: Path, target_tokens: int, chunk_size: int, seed: int) -> list[tuple[str, list[int]]]:
    rng = random.Random(seed)
    dev_root = xxq_dir.parent
    code_dirs = [
        xxq_dir / "src", xxq_dir / "tools",
        dev_root / "basalt", dev_root / "exllamav3", dev_root / "llama.cpp" / "src",
        dev_root / "llama.cpp" / "ggml" / "src", dev_root / "Strata",
        Path("/usr/include"),
    ]
    py_dirs = [Path("/usr/lib/python3.14"), xxq_dir / "server", xxq_dir / "benchmark", dev_root / "exllamav3"]
    prose_dirs = [
        xxq_dir / "docs", dev_root / "docs", dev_root / "llama.cpp" / "docs",
        Path("/usr/share/doc"),
    ]
    per_group = target_tokens // 3
    groups = [
        ("cpp_cuda", collect_files(code_dirs, {".cpp", ".hpp", ".cu", ".cuh", ".c", ".h"}, per_group * 6, rng)),
        ("py_sh_cfg", collect_files(py_dirs, {".py", ".sh", ".json", ".toml", ".jinja", ".yaml"}, per_group * 6, rng)),
        ("prose_md", collect_files(prose_dirs, {".md", ".txt", ".rst"}, per_group * 6, rng, skip_lic=True)),
    ]
    chunks: list[tuple[str, list[int]]] = []
    for name, files in groups:
        buf: list[int] = []
        used = 0
        for p in files:
            if used >= per_group:
                break
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(txt) < 200:
                continue
            ids = tok.encode(txt + "\n\n", parse_special=False)
            if not ids:
                continue
            buf.extend(ids)
            used += len(ids)
            while len(buf) >= chunk_size:
                chunks.append((f"{name}_{len(chunks)}", buf[:chunk_size]))
                buf = buf[chunk_size:]
                if used >= per_group:
                    break
        if len(buf) >= 2048 and used < per_group:
            chunks.append((f"{name}_{len(chunks)}", buf[:chunk_size]))
    rng.shuffle(chunks)
    return chunks


def load_context_snippets(xxq_dir: Path, seed: int) -> list[str]:
    rng = random.Random(seed)
    files = collect_files([xxq_dir / "src", xxq_dir / "docs", xxq_dir / "server" / "serve"], {".cpp", ".hpp", ".md", ".py"}, 2_000_000, rng, skip_lic=True)
    snips = []
    for p in files[:40]:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) >= 1200:
            snips.append(txt[:3600])
    return snips


def audit_trace(path: Path) -> dict:
    import numpy as np

    sz = path.stat().st_size
    with open(path, "rb") as f:
        m = f.read(8)
        if m != b"XXQTRC1\x00":
            raise ValueError(f"{path}: bad magic {m!r}")
        ver, nl, ne, tk, hd, _ = struct.unpack("<6I", f.read(24))
        lk = nl * tk
        off = np.arange(nl, dtype=np.int32)[:, None] * ne
        seen = np.zeros(nl * ne, dtype=bool)
        nrec = ntok = nnew = nhas = nan_h = zero_h = nan_rw = bad_id = 0
        rows_hist: dict[int, int] = {}
        last_good = 32
        while True:
            rh = f.read(16)
            if len(rh) < 16:
                break
            rows, acc, nr, hh = struct.unpack("<4i", rh)
            hb = f.read(2 * hd)
            sb = f.read(rows * lk)
            rb = f.read(2 * rows * lk)
            if len(hb) < 2 * hd or len(sb) < rows * lk or len(rb) < 2 * rows * lk:
                break
            last_good += 16 + 2 * hd + rows * lk + 2 * rows * lk
            nrec += 1
            ntok += rows
            nnew += int(nr != 0)
            nhas += int(hh != 0)
            rows_hist[rows] = rows_hist.get(rows, 0) + 1
            if nrec <= 500 or nrec % 50 == 0:
                h = np.frombuffer(hb, dtype="<f2")
                if not np.isfinite(h).all():
                    nan_h += 1
                if not (h != 0).any():
                    zero_h += 1
                rw = np.frombuffer(rb, dtype="<f2")
                if not np.isfinite(rw).all():
                    nan_rw += 1
            sel = np.frombuffer(sb, dtype=np.uint8).reshape(rows, nl, tk)
            if (sel >= ne).any():
                bad_id += 1
            seen[(sel.astype(np.int32) + off[None]).reshape(-1)] = True
    return dict(
        path=str(path), size_mb=round(sz / (1024 * 1024), 1), version=ver,
        records=nrec, tokens=ntok, new_req=nnew, has_hidden=nhas,
        rows_hist=rows_hist, expert_cov=int(seen.sum()), total_experts=nl * ne,
        expert_cov_pct=round(100.0 * float(seen.mean()), 2),
        nan_h=nan_h, zero_h=zero_h, nan_rw=nan_rw, bad_id=bad_id,
        trailing_bytes=sz - last_good,
    )


def run_jobs(xxq_dir: Path, model_dir: str, out: Path, manifest_p: Path, max_context: int, mtp: int, dump_prefill: bool, jobs: list[tuple[str, list[int], int, float]]):
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_p.read_text()) if manifest_p.is_file() else {"done": []}
    done_set = set(manifest["done"])
    todo = [j for j in jobs if j[0] not in done_set]
    if not todo:
        print(f"[skip] {out.name}: all {len(jobs)} jobs already done", flush=True)
        return
    env = os.environ.copy()
    env["XXQ_DUMP_TRACE"] = str(out)
    env["XXQ_DUMP_PREFILL"] = "1" if dump_prefill else "0"
    env["XXQ_WARMUP"] = "0"
    env["XXQ_DECODE_FADVISE"] = "0"
    cmd = [
        str(xxq_dir / "build" / "xxq-engine"),
        "--serve", "--model", model_dir,
        "--max-context", str(max_context),
        "--mtp", str(mtp),
        "--no-warmup", "--no-vision",
        "--trace", str(out),
    ]
    if dump_prefill:
        cmd.append("--trace-prefill")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
    assert proc.stdin and proc.stdout
    try:
        while True:
            ln = proc.stdout.readline()
            if not ln:
                raise RuntimeError("xxq-engine exited before READY")
            if ln.startswith("READY "):
                print(f"[engine] {ln.strip()} (todo={len(todo)}/{len(jobs)})", flush=True)
                break
        total_tok = 0
        for idx, (tag, ids, max_new, temp) in enumerate(todo):
            if temp > 0:
                opts = f"cache_prompt=0 temperature={temp} top_p=0.95 top_k=20 ignore_eos=1 seed={2000 + idx}"
            else:
                opts = "cache_prompt=0 temperature=0 ignore_eos=1"
            proc.stdin.write(f"GEN {max_new} {opts} {','.join(map(str, ids))}\n")
            proc.stdin.flush()
            while True:
                ln = proc.stdout.readline()
                if not ln:
                    raise RuntimeError(f"engine died during {tag}")
                if ln.startswith("ERR "):
                    raise RuntimeError(f"engine error during {tag}: {ln.strip()}")
                if ln.startswith("DONE "):
                    parts = ln.split()
                    gen_n, prompt_n = int(parts[1]), int(parts[2])
                    pf_ms, dec_ms = float(parts[3]), float(parts[4])
                    pf_tps = prompt_n * 1000.0 / pf_ms if pf_ms > 0 else 0.0
                    dec_tps = gen_n * 1000.0 / dec_ms if dec_ms > 0 else 0.0
                    total_tok += prompt_n if dump_prefill else gen_n
                    manifest["done"].append(tag)
                    manifest_p.write_text(json.dumps(manifest, indent=1))
                    print(f"[{len(manifest['done'])}/{len(jobs)}] {tag:24s} p={prompt_n:5d} ({pf_tps:6.1f}/s) g={gen_n:4d} ({dec_tps:4.1f}/s) tot={total_tok}", flush=True)
                    break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def build_decode_jobs(mode: str, round_idx: int, tok, xxq_dir: Path, max_new: int, mtp: int, seed: int) -> list[tuple[str, list[int], int, float]]:
    snips = load_context_snippets(xxq_dir, seed + round_idx * 17)
    jobs = []
    if mode == "decode-round":
        # 4 balanced rounds of 24 prompts (3 per domain x 8 domains).
        items = []
        for dom, plist in TRAIN_PROMPTS.items():
            sl = plist[round_idx * 3:(round_idx + 1) * 3]
            for j, p in enumerate(sl):
                items.append((f"r{round_idx}_{dom}_{j}", p))
    elif mode == "decode-val":
        items = [(f"val_{dom}_{j}", p) for dom, plist in VAL_PROMPTS.items() for j, p in enumerate(plist)]
    else:
        items = [(f"test_{dom}_{j}", p) for dom, plist in TEST_PROMPTS.items() for j, p in enumerate(plist)]

    for i, (tag, prompt) in enumerate(items):
        # 1/3 medium-context excerpts so the forecaster learns real mid-context routing too.
        ctx = snips[i % len(snips)] if (snips and i % 3 == 2) else ""
        # 70% greedy MTP (m=2), 30% sampled (m=1).
        temp = 0.6 if (mtp > 0 and i % 10 in (3, 6, 9)) else 0.0
        jobs.append((tag, chat_ids(tok, prompt, ctx), max_new, temp))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prefill", "decode-round", "decode-val", "decode-test"], required=True)
    ap.add_argument("--round", type=int, default=0, help="0..3 for decode-round")
    ap.add_argument("--xxq-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefill-tokens", type=int, default=480000)
    ap.add_argument("--chunk-size", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--mtp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    xxq_dir = Path(args.xxq_dir).resolve()
    out = Path(args.out).resolve()
    manifest_p = out.with_suffix(".manifest.json")
    tok = load_tokenizer(xxq_dir)

    if args.mode == "prefill":
        chunks = build_prefill_chunks(tok, xxq_dir, args.prefill_tokens, args.chunk_size, args.seed)
        jobs = [(tag, ids, 0, 0.0) for tag, ids in chunks]
        print(f"prefill: {len(jobs)} chunks, ~{sum(len(j[1]) for j in jobs)} tokens -> {out}", flush=True)
        run_jobs(xxq_dir, args.model, out, manifest_p, max(args.max_context, args.chunk_size + 512), 0, True, jobs)
    else:
        jobs = build_decode_jobs(args.mode, args.round, tok, xxq_dir, args.max_new, args.mtp, args.seed)
        print(f"{args.mode} (round={args.round}): {len(jobs)} prompts x {args.max_new} tok -> {out}", flush=True)
        run_jobs(xxq_dir, args.model, out, manifest_p, args.max_context, args.mtp, False, jobs)

    rep = audit_trace(out)
    print(f"AUDIT: {json.dumps(rep)}", flush=True)
    if rep["nan_h"] or rep["nan_rw"] or rep["bad_id"] or rep["trailing_bytes"]:
        raise SystemExit(f"quality check failed on {out}: {rep}")


if __name__ == "__main__":
    main()
