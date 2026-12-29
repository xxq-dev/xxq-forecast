#!/usr/bin/env python3
"""Evaluate xxq forecaster prediction quality on XXQTRC1 traces."""
import argparse, json, os, time, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_io import load_trace, load_model, NumpyForecaster

RS = (1, 2, 5, 17)
RL = (1, 3, 12, 48)
RUNTIME_W = (1.0, 0.25, 0.05, 0.0)
BCE_W = (1.0, 1.0, 1.0, 0.5)
KS_GLOBAL = (64, 128, 256, 384, 512, 1024)


def auc_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """AUC and average precision for binary labels."""
    n = len(scores)
    npos = int(labels.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float('nan'), float('nan')
    # AUC: ascending scores, average ranks for ties.
    order = np.argsort(scores, kind='mergesort')
    s = scores[order]
    y = labels[order].astype(np.float64)
    change = np.r_[True, s[1:] != s[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    avg_ranks = (starts + 1 + ends) / 2.0  # 1-based avg rank for positions [start, end)
    ranks = np.repeat(avg_ranks, ends - starts)
    auc = (ranks[y > 0].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    # AP: descending scores.
    order = np.argsort(-scores, kind='mergesort')
    yd = labels[order].astype(np.float64)
    tp = np.cumsum(yd)
    prec = tp / np.arange(1, n + 1)
    ap = float(np.sum(prec * yd) / npos)
    return float(auc), ap


def per_window_metrics(q: np.ndarray, y: np.ndarray, labels: np.ndarray):
    auc, ap = auc_ap(q, labels)
    return auc, ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', required=True)
    ap.add_argument('--model', default='/home/e0u/Projects/xxq-dev/xxq-forecast-work/models/best.xxqf1')
    ap.add_argument('--warm', type=int, default=192)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--auc-step', type=int, default=8)
    ap.add_argument('--exact-val', action='store_true')
    args = ap.parse_args()

    t_start = time.time()
    tr = load_trace(args.trace)
    W, P = tr.n_windows, tr.n_pairs
    L, E = tr.n_layers, tr.n_experts
    cfg, tens = load_model(args.model)
    print(f'[load] {args.trace}: W={W} P={P} nnz={len(tr.ids)} model={args.model} in {time.time()-t_start:.1f}s', flush=True)

    # one-hot windows -> cumulative window counts per pair
    onehot = np.zeros((W, P), dtype=np.uint8)
    for t in range(W):
        s, e = int(tr.ptr[t]), int(tr.ptr[t + 1])
        onehot[t, tr.ids[s:e]] = 1
    cum = np.zeros((W + 1, P), dtype=np.uint16)
    np.cumsum(onehot, axis=0, dtype=np.uint16, out=cum[1:])
    print(f'[cum] built cumulative counts in {time.time()-t_start:.1f}s', flush=True)

    fc = NumpyForecaster(cfg, tens)

    # accumulators
    bce_sum = np.zeros(4, dtype=np.float64)
    bce_cnt = np.zeros(4, dtype=np.int64)
    y_sum = np.zeros(4, dtype=np.float64)
    any_sum = np.zeros(4, dtype=np.float64)
    q_sum = np.zeros(4, dtype=np.float64)
    cnt_sum = np.zeros(4, dtype=np.int64)
    # sample AUC/AP per range
    auc_sum = np.zeros(4, dtype=np.float64)
    ap_sum = np.zeros(4, dtype=np.float64)
    auc_n = np.zeros(4, dtype=np.int64)
    # per-layer top8/top16 for R1
    hits8 = 0; hits16 = 0; actual_l = 0; layers_n = 0
    # global topK for R1 with q1 and with runtime score
    hits_q = {k: 0 for k in KS_GLOBAL}
    hits_s = {k: 0 for k in KS_GLOBAL}
    actual_g = 0; n_win = 0
    # weighted-use ranking
    corr_sum = 0.0; corr_n = 0
    capture_sum = {512: 0.0, 1024: 0.0}
    actual_w_sum = 0.0

    eval_count = 0
    # max t needed: R1 valid to W-2; use forecast only up to W-2
    max_t = W - 2
    for t in range(max_t + 1):
        s, e = int(tr.ptr[t]), int(tr.ptr[t + 1])
        fc.update(tr.ids[s:e], tr.counts[s:e], tr.wsum[s:e], int(tr.rows[t]),
                  tr.hidden[t], bool(tr.has_hidden[t]), bool(tr.new_req[t]))
        # exact training validation condition:
        if args.exact_val:
            if t >= W - 65 or t < min(args.warm, W // 5):
                continue
            if (t - min(args.warm, W // 5)) % args.step != 0:
                continue
        else:
            if t < args.warm or t % args.step != 0:
                continue
        pr = fc.forecast()  # [P, 4] expected count = RL * sigmoid
        q = pr / np.asarray(RL, dtype=np.float32)  # predicted fraction/probability

        # all 4 ranges if valid; else skip invalid ranges
        do_auc = (eval_count % args.auc_step == 0)
        eval_count += 1

        ys = []
        for r in range(4):
            lo = t + RS[r]
            hi = lo + RL[r]
            if hi > W:
                ys.append(None)
                continue
            # diff of uint16 cum is safe (hi>lo) but subtract as int32
            y = (cum[hi].astype(np.int32) - cum[lo].astype(np.int32)).astype(np.float32) / RL[r]
            qr = np.clip(q[:, r], 1e-7, 1.0 - 1e-7)
            bce = -(y * np.log(qr) + (1.0 - y) * np.log(1.0 - qr))
            bce_sum[r] += float(bce.sum())
            bce_cnt[r] += P
            y_sum[r] += float(y.sum(dtype=np.float64))
            any_sum[r] += float((y > 0).sum())
            q_sum[r] += float(q[:, r].sum(dtype=np.float64))
            cnt_sum[r] += P
            ys.append(y)
            if do_auc:
                lab = y > 0
                a, apv = auc_ap(q[:, r], lab)
                auc_sum[r] += a
                ap_sum[r] += apv
                auc_n[r] += 1

        # R1 detailed ranking
        if ys[0] is not None:
            y1 = ys[0]
            b1 = y1 > 0
            q1 = q[:, 0]
            # per-layer top8/top16
            q1l = q1.reshape(L, E)
            b1l = b1.reshape(L, E)
            for k, inc in ((8, 'h8'), (16, 'h16')):
                top = np.argpartition(-q1l, k - 1, axis=1)[:, :k]
                h = np.take_along_axis(b1l, top, axis=1).sum()
                if k == 8:
                    hits8 += int(h)
                else:
                    hits16 += int(h)
            actual_l += int(b1l.sum())
            layers_n += L

            n_act = int(b1.sum())
            actual_g += n_act
            n_win += 1
            # global top-K
            order_q = np.argsort(-q1, kind='mergesort')
            sc = pr @ np.asarray(RUNTIME_W, dtype=np.float32)
            order_s = np.argsort(-sc, kind='mergesort')
            for k in KS_GLOBAL:
                kk = min(k, P)
                hits_q[k] += int(b1[order_q[:kk]].sum())
                hits_s[k] += int(b1[order_s[:kk]].sum())

            # weighted future uses (actual counts)
            # c_r = y_r * RL_r (count of windows used in range)
            if ys[1] is not None and ys[2] is not None:
                a_w = (ys[0] * 1.0 + ys[1] * (0.25 * 3.0) + ys[2] * (0.05 * 12.0)).astype(np.float64)
                sc64 = sc.astype(np.float64)
                if a_w.std() > 0 and sc64.std() > 0:
                    corr_sum += float(np.corrcoef(sc64, a_w)[0, 1])
                    corr_n += 1
                tot = a_w.sum()
                actual_w_sum += tot
                for k in capture_sum:
                    capture_sum[k] += float(a_w[order_s[:k]].sum())
        if eval_count % 200 == 0:
            print(f'[run] t={t} eval={eval_count} elapsed={time.time()-t_start:.1f}s', flush=True)

    out = {}
    out['trace'] = args.trace
    out['windows'] = W
    out['tokens'] = int(tr.rows.sum())
    out['eval_windows_forecast'] = eval_count
    out['warm'] = args.warm
    out['step'] = args.step
    out['ranges'] = {}
    bces = []
    for r in range(4):
        bce = bce_sum[r] / max(bce_cnt[r], 1)
        bces.append(bce)
        out['ranges'][f'R{r+1}'] = {
            'windows': int(bce_cnt[r] // P),
            'bce': bce,
            'mean_y': y_sum[r] / max(cnt_sum[r], 1),
            'any_rate': any_sum[r] / max(cnt_sum[r], 1),
            'mean_q': q_sum[r] / max(cnt_sum[r], 1),
            'auc_mean_per_window': float(auc_sum[r] / max(auc_n[r], 1)),
            'ap_mean_per_window': float(ap_sum[r] / max(auc_n[r], 1)),
            'auc_windows': int(auc_n[r]),
        }
    out['weighted_bce_trainer_1_1_1_0p5'] = float(np.dot(bces, BCE_W) / sum(BCE_W))
    out['mean_bce_4ranges'] = float(np.mean(bces))
    out['r1_per_layer'] = {
        'top8_precision': hits8 / max(layers_n * 8, 1),
        'top8_recall': hits8 / max(actual_l, 1),
        'top16_precision': hits16 / max(layers_n * 16, 1),
        'top16_recall': hits16 / max(actual_l, 1),
        'windows': n_win,
    }
    out['r1_global'] = {
        'mean_actual_pairs': actual_g / max(n_win, 1),
        'q1': {str(k): {'precision': hits_q[k] / max(n_win * k, 1), 'recall': hits_q[k] / max(actual_g, 1)} for k in KS_GLOBAL},
        'runtime_score': {str(k): {'precision': hits_s[k] / max(n_win * k, 1), 'recall': hits_s[k] / max(actual_g, 1)} for k in KS_GLOBAL},
    }
    out['runtime_weighted_future'] = {
        'pearson_r_mean_per_window': corr_sum / max(corr_n, 1),
        'windows': corr_n,
        'capture': {str(k): capture_sum[k] / max(actual_w_sum, 1e-12) for k in capture_sum},
    }
    out['elapsed_s'] = time.time() - t_start
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
