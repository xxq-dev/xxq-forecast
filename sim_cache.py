#!/usr/bin/env python3
"""Faithful 3-tier cache simulator matching xxq's VRAM + pinned RAM + Tier-3 hierarchy.

Compares:
  - xxq_current    : LFU-32 over LRU tail (decay shift 24), reactive promote_expert_demote
  - xxq_tuned      : tuned decay / full-tier LFU / admission threshold baseline
  - forecast_evict : learned forecaster for VRAM/RAM eviction + admission (0 extra swaps)
  - forecast_swap  : learned forecaster + async proactive RAM->VRAM swaps between windows
  - oracle         : future-knowing ceiling with identical VRAM/RAM tier capacities
"""
import argparse
import numpy as np

from trace_io import TraceData, load_model, load_trace, NumpyForecaster, RANGE_START, RANGE_LEN


def compute_rank_scores(trace: TraceData) -> np.ndarray:
    """Popularity counts [n_pairs] from a trace (pass train trace only for zero leakage)."""
    return np.bincount(trace.ids.astype(np.int64), weights=trace.counts.astype(np.float64), minlength=trace.n_pairs)


def future_values(trace: TraceData, t: int, ws: tuple[float, float, float, float]) -> np.ndarray:
    """Oracle expected uses over (R1, R2, R3, R4) starting after window t."""
    vals = np.zeros(trace.n_pairs, dtype=np.float32)
    end = trace.n_windows
    for r, w in enumerate(ws):
        if w == 0.0:
            continue
        lo = t + RANGE_START[r]
        hi = min(lo + RANGE_LEN[r], end)
        if lo < hi:
            s, e = int(trace.ptr[lo]), int(trace.ptr[hi])
            vals += w * np.bincount(trace.ids[s:e].astype(np.int64), minlength=trace.n_pairs).astype(np.float32)
    return vals


def parse_ws(s: str) -> tuple[float, float, float, float]:
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"expected 4 comma-separated weights (R1,R2,R3,R4), got {s}")
    return (parts[0], parts[1], parts[2], parts[3])


def precompute_forecasts(trace: TraceData, fc: NumpyForecaster) -> np.ndarray:
    """Run forecaster once over trace -> float32 [W, n_pairs, 4] predicted counts."""
    fc.reset()
    out = np.zeros((trace.n_windows, trace.n_pairs, 4), dtype=np.float32)
    for t in range(trace.n_windows):
        s, e = int(trace.ptr[t]), int(trace.ptr[t + 1])
        fc.update(trace.ids[s:e], trace.counts[s:e], trace.wsum[s:e], int(trace.rows[t]),
                  trace.hidden[t], bool(trace.has_hidden[t]), bool(trace.new_req[t]))
        out[t] = fc.forecast()
    return out


def simulate(
    trace: TraceData,
    vram_slots: int,
    ram_slots: int,
    policy: str,
    init_ranking: np.ndarray,
    preds: np.ndarray | None = None,
    vram_ws: tuple[float, float, float, float] = (0.25, 0.25, 1.0, 0.25),
    ram_ws: tuple[float, float, float, float] = (0.25, 0.25, 1.0, 1.0),
    admit_margin: float = 0.0,
    swap_budget: int = 0,
    swap_theta: float = 0.0,
    decay_shift: int = 24,
    lru_sample: int = 32,
    warm_windows: int = 256,
    freq_decay_per_win: float = 1.0,
    ram_fc: bool = False,
) -> dict:
    """Simulate window-by-window decode on xxq's 3-tier cache (disjoint VRAM & RAM)."""
    n_pairs = trace.n_pairs
    tier = np.zeros(n_pairs, dtype=np.int8)
    tier[init_ranking[:vram_slots]] = 2
    tier[init_ranking[vram_slots:vram_slots + ram_slots]] = 1
    vram_cnt = int((tier == 2).sum())
    ram_cnt = int((tier == 1).sum())

    last_touch_v = np.zeros(n_pairs, dtype=np.int64)
    last_touch_r = np.zeros(n_pairs, dtype=np.int64)
    freq = np.zeros(n_pairs, dtype=np.float32)
    touch_clk = 1
    accesses = 0
    decay_mask = (1 << decay_shift) - 1

    vw = np.asarray(vram_ws, dtype=np.float32)
    rw = np.asarray(ram_ws, dtype=np.float32)
    v_scores = np.zeros(n_pairs, dtype=np.float32)
    r_scores = np.zeros(n_pairs, dtype=np.float32)
    have_scores = False

    stats = dict(
        windows=0, uses=0, vram_hits=0, ram_hits=0, disk_misses=0,
        vram_misses_uniq=0, disk_misses_uniq=0, promotions=0, proactive_swaps=0,
    )
    pending_in: np.ndarray | None = None
    pending_out: np.ndarray | None = None

    def pick_victim_lfu(in_tier: int, protect_layer: int, use_lru_arr: np.ndarray) -> int:
        cand = np.flatnonzero(tier == in_tier)
        if in_tier == 2 and protect_layer >= 0:
            ok = cand[(cand // trace.n_experts) != protect_layer]
            if len(ok):
                cand = ok
        if lru_sample > 0 and len(cand) > lru_sample:
            tail_idx = np.argpartition(use_lru_arr[cand], lru_sample)[:lru_sample]
            cand = cand[tail_idx]
        f = freq[cand]
        tied = cand[f == f.min()]
        return int(tied[np.argmin(use_lru_arr[tied])])

    def pick_victim_score(in_tier: int, protect_layer: int, scores: np.ndarray) -> int:
        cand = np.flatnonzero(tier == in_tier)
        if in_tier == 2 and protect_layer >= 0:
            ok = cand[(cand // trace.n_experts) != protect_layer]
            if len(ok):
                cand = ok
        return int(cand[np.argmin(scores[cand])])

    for t in range(trace.n_windows):
        if pending_in is not None:
            for s_in, s_out in zip(pending_in, pending_out):
                if tier[s_in] == 1 and tier[s_out] == 2:
                    tier[s_in] = 2
                    tier[s_out] = 1
                    last_touch_v[s_in] = touch_clk
                    last_touch_r[s_out] = touch_clk
            pending_in = pending_out = None

        s, e = int(trace.ptr[t]), int(trace.ptr[t + 1])
        used = trace.ids[s:e].astype(np.int64)
        cnt = trace.counts[s:e].astype(np.int64)

        if policy == "oracle":
            v_scores = future_values(trace, t - 1, vram_ws)
            r_scores = future_values(trace, t - 1, ram_ws)
            have_scores = True

        count_this = t >= warm_windows
        if count_this:
            stats["windows"] += 1
            stats["uses"] += int(cnt.sum())

        for u, c in zip(used, cnt):
            touch_clk += 1
            accesses += 1
            if freq_decay_per_win == 1.0 and (accesses & decay_mask) == 0:
                freq *= 0.5
            freq[u] += 8.0
            tr = tier[u]
            if tr == 2:
                if count_this:
                    stats["vram_hits"] += int(c)
                last_touch_v[u] = touch_clk
                continue
            layer = int(u // trace.n_experts)
            if count_this:
                stats["vram_misses_uniq"] += 1
            if tr == 1:
                if count_this:
                    stats["ram_hits"] += int(c)
                last_touch_r[u] = touch_clk
            else:
                if count_this:
                    stats["disk_misses"] += int(c)
                    stats["disk_misses_uniq"] += 1

            if vram_cnt < vram_slots:
                if tr == 1:
                    ram_cnt -= 1
                tier[u] = 2
                vram_cnt += 1
                last_touch_v[u] = touch_clk
                if count_this:
                    stats["promotions"] += 1
                continue

            use_fc = policy in ("forecast_evict", "forecast_swap", "oracle") and have_scores
            if use_fc:
                vict_v = pick_victim_score(2, layer, v_scores)
                admit = v_scores[u] >= v_scores[vict_v] + admit_margin
            else:
                vict_v = pick_victim_lfu(2, layer, last_touch_v)
                admit = (policy == "xxq_current") or (freq[u] >= freq[vict_v] + admit_margin)

            if admit:
                if tr == 1:
                    tier[u] = 2
                    tier[vict_v] = 1
                    last_touch_v[u] = touch_clk
                    last_touch_r[vict_v] = touch_clk
                else:
                    if ram_cnt < ram_slots:
                        ram_cnt += 1
                    else:
                        vict_r = pick_victim_score(1, -1, r_scores) if (use_fc and ram_fc) else pick_victim_lfu(1, -1, last_touch_r)
                        tier[vict_r] = 0
                    tier[u] = 2
                    tier[vict_v] = 1
                    last_touch_v[u] = touch_clk
                    last_touch_r[vict_v] = touch_clk
                if count_this:
                    stats["promotions"] += 1
            elif tr == 0 and ram_slots > 0:
                if ram_cnt < ram_slots:
                    ram_cnt += 1
                else:
                    vict_r = pick_victim_score(1, -1, r_scores) if (use_fc and ram_fc) else pick_victim_lfu(1, -1, last_touch_r)
                    tier[vict_r] = 0
                tier[u] = 1
                last_touch_r[u] = touch_clk

        if freq_decay_per_win < 1.0:
            freq *= freq_decay_per_win

        if preds is not None and policy in ("forecast_evict", "forecast_swap"):
            v_scores = preds[t] @ vw
            r_scores = preds[t] @ rw
            have_scores = True

        if swap_budget > 0 and policy in ("forecast_swap", "oracle") and have_scores:
            sw_scores = future_values(trace, t, vram_ws) if policy == "oracle" else v_scores
            cands = np.flatnonzero(tier == 1)
            victs = np.flatnonzero(tier == 2)
            if len(cands) and len(victs):
                k = min(swap_budget, len(cands), len(victs))
                ci = cands[np.argsort(-sw_scores[cands], kind="stable")[:k]]
                vi = victs[np.argsort(sw_scores[victs], kind="stable")[:k]]
                keep = (sw_scores[ci] - sw_scores[vi]) > swap_theta
                if keep.any():
                    pending_in = ci[keep]
                    pending_out = vi[keep]
                    if count_this:
                        stats["proactive_swaps"] += int(keep.sum())

    uses = max(1, stats["uses"])
    wins = max(1, stats["windows"])
    stats["vram_hit_pct"] = 100.0 * stats["vram_hits"] / uses
    stats["ram_hit_pct"] = 100.0 * stats["ram_hits"] / uses
    stats["disk_miss_pct"] = 100.0 * stats["disk_misses"] / uses
    stats["vram_miss_per_win"] = stats["vram_misses_uniq"] / wins
    stats["disk_miss_per_win"] = stats["disk_misses_uniq"] / wins
    stats["promo_per_win"] = stats["promotions"] / wins
    stats["swap_per_win"] = stats["proactive_swaps"] / wins
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--train-rank", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--contexts", default="200k,300k,512k")
    ap.add_argument("--vram-weights", default="1.0,0.25,0.05,0.0")
    ap.add_argument("--ram-weights", default="0.25,0.25,0.5,1.0")
    ap.add_argument("--ram-forecast", action="store_true", help="also evict RAM tier by forecast (default: LFU-32 matching engine)")
    ap.add_argument("--admit-margin", type=float, default=0.0)
    ap.add_argument("--swap-budget", type=int, default=0)
    ap.add_argument("--swap-theta", type=float, default=0.15)
    ap.add_argument("--warm", type=int, default=256)
    ap.add_argument("--no-oracle", action="store_true")
    args = ap.parse_args()

    presets = {"200k": (1816, 3843), "300k": (1773, 3995), "512k": (1671, 2458)}
    tr_val = load_trace(args.val)
    tr_rank = load_trace(args.train_rank)
    init_ranking = np.argsort(-compute_rank_scores(tr_rank), kind="stable")
    vws = parse_ws(args.vram_weights)
    rws = parse_ws(args.ram_weights)

    preds = None
    if args.model:
        mcfg, mt = load_model(args.model)
        preds = precompute_forecasts(tr_val, NumpyForecaster(mcfg, mt))

    for ctx in args.contexts.split(","):
        vram, ram = presets[ctx]
        print(f"\n=== {ctx} (VRAM={vram}, RAM={ram}, vws={vws}, rws={rws}, admit={args.admit_margin}) ===")
        print(f"{'policy':20s} {'VRAM%':>7s} {'RAM%':>7s} {'Disk%':>7s} {'vMiss/w':>8s} {'dMiss/w':>8s} {'prom/w':>7s} {'swap/w':>7s}")
        configs = [
            ("xxq_current", dict(lru_sample=32, decay_shift=24)),
            ("xxq_tuned_lru", dict(lru_sample=0, freq_decay_per_win=0.97, admit_margin=0.0)),
        ]
        if preds is not None:
            configs.append(("forecast_evict", dict(preds=preds, vram_ws=vws, ram_ws=rws, admit_margin=args.admit_margin, ram_fc=args.ram_forecast)))
            if args.swap_budget > 0:
                configs.append(("forecast_swap", dict(preds=preds, vram_ws=vws, ram_ws=rws, admit_margin=args.admit_margin, swap_budget=args.swap_budget, swap_theta=args.swap_theta, ram_fc=args.ram_forecast)))
        if not args.no_oracle:
            configs.append(("oracle_evict", dict(vram_ws=vws, ram_ws=rws, admit_margin=args.admit_margin, ram_fc=args.ram_forecast)))
        for name, kw in configs:
            pol = "oracle" if name.startswith("oracle") else name
            r = simulate(tr_val, vram, ram, pol, init_ranking, warm_windows=args.warm, **kw)
            print(f"{name:20s} {r['vram_hit_pct']:6.2f}% {r['ram_hit_pct']:6.2f}% {r['disk_miss_pct']:6.2f}% "
                  f"{r['vram_miss_per_win']:8.2f} {r['disk_miss_per_win']:8.2f} {r['promo_per_win']:7.2f} {r['swap_per_win']:7.2f}")


if __name__ == "__main__":
    main()
