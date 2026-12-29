"""Shared XXQTRC1 trace reader and XXQF1 forecaster model format I/O (NumPy only)."""
from dataclasses import dataclass
import hashlib
import struct
import numpy as np

TRC_MAGIC = b"XXQTRC1\x00"
TRC_VERSION = 1

MODEL_MAGIC = b"XXQF1\x00\x00\x00"
MODEL_VERSION = 2

RANGE_START = (1, 2, 5, 17)
RANGE_LEN = (1, 3, 12, 48)
N_RANGES = 4
HORIZON = 64

USE_HALF_LIVES = (1.0, 4.0, 16.0, 64.0, 256.0)
N_EMA = len(USE_HALF_LIVES)
AGE_CAP = 4096
REQ_AGE_CAP = 65536


@dataclass
class TraceData:
    n_layers: int
    n_experts: int
    top_k: int
    hidden_dim: int
    rows: np.ndarray        # [W] int32
    accepted: np.ndarray    # [W] int32
    new_req: np.ndarray     # [W] bool
    has_hidden: np.ndarray  # [W] bool
    hidden: np.ndarray      # [W, hidden_dim] float16
    ptr: np.ndarray         # [W + 1] int64 into unique pair arrays
    ids: np.ndarray         # [NNZ] uint16 (layer * n_experts + expert)
    counts: np.ndarray      # [NNZ] uint8 (how many rows in window used pair)
    wsum: np.ndarray        # [NNZ] float16 (sum of router weights in window for pair)

    @property
    def n_windows(self) -> int:
        return len(self.rows)

    @property
    def n_pairs(self) -> int:
        return self.n_layers * self.n_experts


def load_trace(path: str, group_rows: int = 1, max_records: int = 0) -> TraceData:
    """Read an XXQTRC1 file into CSR per-window sparse routing + fp16 hidden states.

    Streams record-by-record so large (~1+ GiB) prefill traces stay low-RAM.
    If group_rows > 1 and records have rows==1 (e.g. causal prefill tokens), consecutive
    tokens within the same request are grouped into multi-row windows to match MTP decode cadence.
    """
    with open(path, "rb") as f:
        hdr = f.read(32)
        if len(hdr) < 32 or hdr[:8] != TRC_MAGIC:
            raise ValueError(f"{path}: not an XXQTRC1 file")
        version, n_layers, n_experts, top_k, hidden_dim, _res = struct.unpack_from("<6I", hdr, 8)
        if version != TRC_VERSION:
            raise ValueError(f"{path}: unsupported version {version}")

        lk = n_layers * top_k
        offsets = np.arange(n_layers, dtype=np.int32)[:, None] * n_experts
        out_rows, out_acc, out_new, out_has_h, out_h = [], [], [], [], []
        ptr = [0]
        all_ids, all_cnt, all_wsum = [], [], []

        def read_one():
            rh = f.read(16)
            if len(rh) < 16:
                return None
            rows, accepted, new_req, has_h = struct.unpack("<4i", rh)
            h_raw = f.read(2 * hidden_dim)
            n_ent = rows * lk
            s_raw = f.read(n_ent)
            rw_raw = f.read(2 * n_ent)
            if len(h_raw) < 2 * hidden_dim or len(s_raw) < n_ent or len(rw_raw) < 2 * n_ent:
                return None
            return rows, accepted, bool(new_req), bool(has_h), h_raw, s_raw, rw_raw

        n_read = 0
        nxt = read_one()
        while nxt is not None:
            grp = [nxt]
            n_read += 1
            nxt = read_one() if (max_records <= 0 or n_read < max_records) else None
            if group_rows > 1 and grp[0][0] == 1:
                while len(grp) < group_rows and nxt is not None and nxt[0] == 1 and not nxt[2]:
                    grp.append(nxt)
                    n_read += 1
                    nxt = read_one() if (max_records <= 0 or n_read < max_records) else None
            tot_rows = sum(g[0] for g in grp)
            tot_acc = sum(g[1] for g in grp)
            last = grp[-1]
            out_rows.append(tot_rows)
            out_acc.append(tot_acc)
            out_new.append(grp[0][2])
            out_has_h.append(last[3])
            out_h.append(np.frombuffer(last[4], dtype="<f2", count=hidden_dim).copy())

            if len(grp) == 1:
                rows, _acc, _nr, _hh, _hr, s_raw, rw_raw = grp[0]
                sel = np.frombuffer(s_raw, dtype=np.uint8, count=rows * lk).reshape(rows, n_layers, top_k)
                rw = np.frombuffer(rw_raw, dtype="<f2", count=rows * lk).reshape(rows, n_layers, top_k).astype(np.float32)
                flat_ids = (sel.astype(np.int32) + offsets[None, :, :]).reshape(-1)
                flat_w = rw.reshape(-1)
            else:
                pair_list, w_list = [], []
                for rows, _acc, _nr, _hh, _hr, s_raw, rw_raw in grp:
                    sel = np.frombuffer(s_raw, dtype=np.uint8, count=rows * lk).reshape(rows, n_layers, top_k)
                    rw = np.frombuffer(rw_raw, dtype="<f2", count=rows * lk).reshape(rows, n_layers, top_k).astype(np.float32)
                    pair_list.append((sel.astype(np.int32) + offsets[None, :, :]).reshape(-1))
                    w_list.append(rw.reshape(-1))
                flat_ids = np.concatenate(pair_list)
                flat_w = np.concatenate(w_list)

            uniq, inv, cnt = np.unique(flat_ids, return_inverse=True, return_counts=True)
            wsum = np.zeros(len(uniq), dtype=np.float32)
            np.add.at(wsum, inv, flat_w)
            all_ids.append(uniq.astype(np.uint16))
            all_cnt.append(np.minimum(cnt, 255).astype(np.uint8))
            all_wsum.append(wsum.astype(np.float16))
            ptr.append(ptr[-1] + len(uniq))

    return TraceData(
        n_layers=n_layers,
        n_experts=n_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        rows=np.asarray(out_rows, np.int32),
        accepted=np.asarray(out_acc, np.int32),
        new_req=np.asarray(out_new, bool),
        has_hidden=np.asarray(out_has_h, bool),
        hidden=np.stack(out_h, axis=0) if out_h else np.zeros((0, hidden_dim), np.float16),
        ptr=np.asarray(ptr, np.int64),
        ids=np.concatenate(all_ids) if all_ids else np.zeros(0, np.uint16),
        counts=np.concatenate(all_cnt) if all_cnt else np.zeros(0, np.uint8),
        wsum=np.concatenate(all_wsum) if all_wsum else np.zeros(0, np.float16),
    )


def save_model(path: str, cfg: dict, tensors: dict):
    """Write compact flat FP32 XXQF1 binary loaded by C++ ExpertForecaster.

    cfg keys: n_layers, n_experts, ctx_dim, embed_dim, width, n_topic, use_rw, use_route,
              hl_min, hl_max, w_r1, w_r2, w_r3, w_r4
    """
    n_tensors = len(tensors)
    use_route = bool(cfg.get("use_route", False))
    flags = (1 if cfg.get("use_rw", False) else 0) | (2 if use_route else 0)
    hdr = struct.pack(
        "<8I6fI",
        MODEL_VERSION + 1 if use_route else MODEL_VERSION,
        int(cfg["n_layers"]),
        int(cfg["n_experts"]),
        int(cfg["ctx_dim"]),
        int(cfg["embed_dim"]),
        int(cfg["width"]),
        int(cfg["n_topic"]),
        flags,
        float(cfg["hl_min"]),
        float(cfg["hl_max"]),
        float(cfg.get("w_r1", 1.0)),
        float(cfg.get("w_r2", 0.25)),
        float(cfg.get("w_r3", 0.05)),
        float(cfg.get("w_r4", 0.0)),
        n_tensors,
    )
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4")
        nb = name.encode("ascii")
        body += struct.pack("<HBB", len(nb), raw.ndim, 0) + nb
        body += struct.pack(f"<{raw.ndim}I", *raw.shape)
        body += raw.tobytes()
    digest = hashlib.sha256(hdr + body).digest()
    with open(path, "wb") as f:
        f.write(MODEL_MAGIC + digest + hdr + body)


def load_model(path: str) -> tuple[dict, dict]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 40 + 56 or data[:8] != MODEL_MAGIC:
        raise ValueError(f"{path}: not an XXQF1 file")
    digest = data[8:40]
    if hashlib.sha256(data[40:]).digest() != digest:
        raise ValueError(f"{path}: checksum mismatch")
    (ver, nl, ne, cd, ed, w, nt, flags, hl_min, hl_max, w1, w2, w3, w4, n_t) = struct.unpack_from("<8I6fI", data, 40)
    if ver not in (MODEL_VERSION, MODEL_VERSION + 1):
        raise ValueError(f"{path}: unsupported version {ver}")
    pos = 40 + struct.calcsize("<8I6fI")
    tensors = {}
    for _ in range(n_t):
        nlen, ndim, _dt = struct.unpack_from("<HBB", data, pos)
        pos += 4
        name = data[pos:pos + nlen].decode("ascii")
        pos += nlen
        shape = struct.unpack_from(f"<{ndim}I", data, pos)
        pos += 4 * ndim
        count = int(np.prod(shape))
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=pos).reshape(shape).copy()
        pos += 4 * count
        tensors[name] = arr
    cfg = dict(
        n_layers=nl, n_experts=ne, ctx_dim=cd, embed_dim=ed, width=w, n_topic=nt,
        use_rw=bool(flags & 1), use_route=bool(flags & 2), version=ver,
        hl_min=hl_min, hl_max=hl_max, w_r1=w1, w_r2=w2, w_r3=w3, w_r4=w4,
    )
    return cfg, tensors


def ema_step(hl):
    return 1.0 - 0.5 ** (1.0 / np.asarray(hl, dtype=np.float64))


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float16).astype(np.float32)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


class NumpyForecaster:
    """Exact NumPy mirror of both PyTorch ForecastNet and C++ ExpertForecaster."""

    def __init__(self, cfg: dict, tensors: dict):
        self.cfg = cfg
        self.w = tensors
        self.n_pairs = cfg["n_layers"] * cfg["n_experts"]
        self.use_rw = bool(cfg.get("use_rw", False))
        self.use_route = bool(cfg.get("use_route", False))
        hl = np.clip(np.exp(self.w["theta"]), cfg["hl_min"], cfg["hl_max"])
        self.alpha = np.repeat(ema_step(hl).astype(np.float32), cfg["n_experts"], axis=0)
        self.topic_step = ema_step(self.w["topic_hls"]).astype(np.float32)
        self.reset()

    def reset(self):
        self.ema = np.zeros((self.n_pairs, N_EMA), dtype=np.float32)
        self.rw_ema = np.zeros((self.n_pairs, N_EMA), dtype=np.float32) if self.use_rw else None
        self.last_use = np.full(self.n_pairs, -1, dtype=np.int64)
        self.share = np.zeros(self.n_pairs, dtype=np.float32)
        self.last_rw = np.zeros(self.n_pairs, dtype=np.float32) if self.use_rw else None
        self.t = -1
        self.avg = np.zeros((len(self.topic_step), self.cfg["ctx_dim"]), dtype=np.float32)
        self.ctx = np.zeros(self.cfg["ctx_dim"], dtype=np.float32)
        self.topic_shift = np.zeros(len(self.topic_step), dtype=np.float32)
        self.new_req = False
        self.req_age = -1

    def update(self, used: np.ndarray, counts: np.ndarray, wsum: np.ndarray, rows: int,
               hidden: np.ndarray, has_hidden: bool, new_request: bool):
        self.t += 1
        u = used.astype(np.int64)
        self.ema -= self.alpha * self.ema
        self.ema[u] += self.alpha[u]
        self.last_use[u] = self.t
        self.share[:] = 0.0
        if rows > 0:
            self.share[u] = counts.astype(np.float32) / float(rows)
        if self.use_rw:
            self.rw_ema -= self.alpha * self.rw_ema
            rw_val = wsum.astype(np.float32) / max(float(rows), 1.0)
            self.rw_ema[u] += self.alpha[u] * rw_val[:, None]
            self.last_rw[:] = 0.0
            self.last_rw[u] = rw_val
        self.req_age = 0 if new_request or self.req_age < 0 else self.req_age + 1
        self.new_req = bool(new_request)
        self.topic_shift[:] = 0.0
        if not has_hidden:
            self.ctx[:] = 0.0
            return
        x = self.ctx = standardize(hidden)
        norms = np.linalg.norm(self.avg, axis=1) * np.linalg.norm(x)
        ok = norms > 1e-12
        self.topic_shift[ok] = 1.0 - (self.avg[ok] @ x) / norms[ok]
        self.avg += self.topic_step[:, None] * (x[None] - self.avg)

    def forecast(self) -> np.ndarray:
        w, c = self.w, self.ctx
        dirs = np.einsum("c,rcd->rd", c, w["U"], optimize=True)
        if self.use_route:
            mix = w["route_mix"]
            wr = mix[:, :N_EMA] @ self.ema.T + mix[:, N_EMA:N_EMA + 1] * self.share[None, :]
            dirs = dirs + wr.astype(np.float32) @ w["R"]
        scores = w["E"] @ dirs.T
        age = np.where(self.last_use >= 0, np.minimum(self.t - self.last_use, AGE_CAP), AGE_CAP)
        feats = [
            self.ema,
            np.log1p(age).astype(np.float32)[:, None],
            (self.last_use < 0).astype(np.float32)[:, None],
            self.share[:, None],
            w["rank_log"][:, None],
        ]
        if self.use_rw:
            feats.extend([self.rw_ema, self.last_rw[:, None]])
        shared = np.concatenate([
            self.topic_shift,
            [np.float32(self.new_req), np.log1p(np.float32(min(self.req_age, REQ_AGE_CAP)))],
        ]).astype(np.float32)
        feats.append(scores)
        feats.append(np.broadcast_to(shared, (self.n_pairs, len(shared))))
        x = np.concatenate(feats, axis=1)
        g = w["film_c2.weight"] @ np.maximum(w["film_c1.weight"] @ c + w["film_c1.bias"], 0.0) + w["film_c2.bias"]
        scale, shift = np.split(g, 2)
        x = np.maximum((1.0 + scale) * (x @ w["mlp.0.weight"].T + w["mlp.0.bias"]) + shift, 0.0)
        x = np.maximum(x @ w["mlp.2.weight"].T + w["mlp.2.bias"], 0.0)
        logits = x @ w["mlp.4.weight"].T + w["mlp.4.bias"] + scores + w["b"]
        return np.asarray(RANGE_LEN, np.float32) / (1.0 + np.exp(-logits))
