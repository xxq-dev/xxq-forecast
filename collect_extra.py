#!/usr/bin/env python3
"""Collect extra diverse decode traces (mtp=0, single-token windows, mixed greedy/sampled)."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_traces as ct

DOMAINS = ['cpp_cuda', 'python_backend', 'polyglot_code', 'debugging_agentic',
           'tech_prose', 'general_prose', 'stem_math', 'structured_ops']
TASKS = {
    'cpp_cuda': [
        'Read the code excerpt and propose a correctness and performance review: list concrete bugs, memory/ordering hazards, and an optimized C++/CUDA sketch.',
        'Analyze the provided systems code, identify bottlenecks and edge cases, then write a focused patch with tests.',
    ],
    'python_backend': [
        'Review the Python/service code excerpt, summarize its control flow, find failure modes, and propose a refactor with tests.',
        'Design an improved implementation of the pattern shown in the excerpt, covering error handling, retries, and observability.',
    ],
    'polyglot_code': [
        'Explain the shown implementation and port its core abstraction to another language with idiomatic error handling.',
        'Compare two designs inspired by the excerpt: discuss invariants, lifetimes/ownership, and performance trade-offs.',
    ],
    'debugging_agentic': [
        'Diagnose the likely root cause of a failure in the code shown, give a minimal reproducing test, and outline safe remediation steps.',
        'Create an incident triage checklist for the subsystem in the excerpt, including metrics, logs, and rollback conditions.',
    ],
    'tech_prose': [
        'Write a concise engineering design memo based on the excerpt, covering requirements, alternatives, failure modes, and rollout plan.',
        'Turn the excerpt into a clear architecture explainer for new team members with concrete trade-offs.',
    ],
    'general_prose': [
        'Explain the idea in the excerpt in plain language with an analogy, then discuss where it breaks down.',
        'Write an engaging educational essay expanding on the concepts in the excerpt with concrete examples.',
    ],
    'stem_math': [
        'Derive the key algorithm/complexity result suggested by the excerpt, state assumptions, and verify with a small example.',
        'Formulate a quantitative analysis of the system in the excerpt, including roofline or probability bounds where applicable.',
    ],
    'structured_ops': [
        'Produce a structured schema/config/checklist for automating the workflow described in the excerpt, with validation rules.',
        'Convert the excerpt into a structured runbook or JSON/YAML specification with error cases and verification steps.',
    ],
}


def collect_snippets(xxq_dir: Path, seed: int, n: int):
    rng = random.Random(seed)
    dev_root = xxq_dir.parent
    roots = [xxq_dir / 'src', xxq_dir / 'tools', xxq_dir / 'docs', dev_root / 'basalt',
             dev_root / 'llama.cpp' / 'src', dev_root / 'Strata', Path('/usr/include')]
    files = []
    for d in roots:
        if not d.exists():
            continue
        for p in d.rglob('*'):
            try:
                if p.is_file() and p.suffix.lower() in (
                        '.cpp', '.cu', '.hpp', '.h', '.py', '.md', '.txt', '.json', '.yaml', '.sh'
                ) and 800 <= p.stat().st_size <= 60000:
                    if not any(x in p.parts for x in ('.git', 'build', '__pycache__')):
                        files.append(p)
            except OSError:
                pass
    rng.shuffle(files)
    snips = []
    for p in files:
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        if len(txt) < 600:
            continue
        start = rng.randrange(0, max(1, len(txt) - 1400))
        rel = str(p.relative_to(dev_root)) if str(p).startswith(str(dev_root)) else str(p)
        snips.append((rel, txt[start:start + 1800]))
        if len(snips) >= n:
            break
    return snips


def build_jobs(xxq_dir: Path, seed: int, max_new: int, round_idx: int):
    tok = ct.load_tokenizer(xxq_dir)
    snips = collect_snippets(xxq_dir, seed + 1000 + round_idx * 37, 48)
    jobs, meta = [], []
    for di, dom in enumerate(DOMAINS):
        for j in range(3):
            src, snip = snips[(di * 3 + j) % len(snips)]
            task = TASKS[dom][j % len(TASKS[dom])]
            tag = f'x{round_idx}_{dom}_{j}'
            ids = ct.chat_ids(tok, task, f'Source: {src}\n{snip}')
            temp = 0.7 if (j == 2 and (di + round_idx) % 3 == 0) else 0.0
            jobs.append((tag, ids, max_new, temp))
            meta.append(dict(tag=tag, domain=dom, source=src, task=task, temp=temp))
    return jobs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xxq-dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--max-new', type=int, default=768)
    ap.add_argument('--max-context', type=int, default=16384)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompts-out', default='')
    args = ap.parse_args()
    xxq_dir = Path(args.xxq_dir).resolve()
    out = Path(args.out).resolve()
    jobs, meta = build_jobs(xxq_dir, args.seed, args.max_new, args.round)
    prompts_out = Path(args.prompts_out) if args.prompts_out else out.with_suffix('.prompts.json')
    prompts_out.parent.mkdir(parents=True, exist_ok=True)
    prompts_out.write_text(json.dumps(meta, indent=1))
    manifest_p = out.with_suffix('.manifest.json')
    print(f'extra decode round={args.round}: {len(jobs)} prompts x {args.max_new} tok, '
          f'total_prompt_ids={sum(len(j[1]) for j in jobs)} -> {out}', flush=True)
    ct.run_jobs(xxq_dir, args.model, out, manifest_p, args.max_context, 0, False, jobs)
    rep = ct.audit_trace(out)
    print(f'AUDIT: {json.dumps(rep)}', flush=True)
    if rep['nan_h'] or rep['nan_rw'] or rep['bad_id'] or rep['trailing_bytes']:
        raise SystemExit(f'quality check failed: {rep}')


if __name__ == '__main__':
    main()
