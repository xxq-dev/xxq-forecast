// Clean native CUDA trainer for XXQF1 MoE expert forecasters (zero Python/PyTorch deps).
// Mirrors tools/forecast/trace_io.py and src/engine/expert_forecast.cpp exactly.
//
// Build:
//   nvcc -O3 -std=c++20 -arch=native tools/forecast/train_forecaster.cu -o build/train-forecaster
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kTrcMagic[8] = {'X', 'X', 'Q', 'T', 'R', 'C', '1', '\0'};
constexpr char kModelMagic[8] = {'X', 'X', 'Q', 'F', '1', '\0', '\0', '\0'};
constexpr uint32_t kModelVersion = 2;
constexpr int kNEma = 5;
constexpr int kNRanges = 4;
constexpr int kRouteMix = kNEma + 1;  // 5 EMAs + current-window share
constexpr int kHorizon = 64;
constexpr int kAgeCap = 4096;
constexpr int kReqAgeCap = 65536;
constexpr int kMaxWidth = 128;
constexpr int kMaxMlpIn = 32;
constexpr float kInitHalfLives[5] = {1.0f, 4.0f, 16.0f, 64.0f, 256.0f};
constexpr float kTopicHalfLives[3] = {4.0f, 32.0f, 256.0f};
constexpr int kNTopic = 3;
constexpr float kHlMin = 0.5f;
constexpr float kHlMax = 4096.0f;

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Compact FIPS 180-4 SHA-256 so exported XXQF1 files carry a valid checksum with zero deps.
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64]{};
    uint64_t len = 0;
    size_t blen = 0;
    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t* p) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffa,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|p[4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i-15],7)^ror(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = ror(w[i-2],17)^ror(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = ror(e,6)^ror(e,11)^ror(e,25);
            uint32_t ch = (e&f)^((~e)&g);
            uint32_t t1 = hh+S1+ch+k[i]+w[i];
            uint32_t S0 = ror(a,2)^ror(a,13)^ror(a,22);
            uint32_t maj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0+maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const uint8_t* data, size_t n) {
        len += n;
        while (n > 0) {
            size_t take = std::min(n, 64 - blen);
            std::memcpy(buf + blen, data, take);
            blen += take; data += take; n -= take;
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }
    void finish(uint8_t out[32]) {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        pad = 0;
        while (blen != 56) update(&pad, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; ++i) lb[i] = (uint8_t)(bits >> (56 - 8*i));
        update(lb, 8);
        for (int i = 0; i < 8; ++i) {
            out[4*i]   = (uint8_t)(h[i]>>24);
            out[4*i+1] = (uint8_t)(h[i]>>16);
            out[4*i+2] = (uint8_t)(h[i]>>8);
            out[4*i+3] = (uint8_t)(h[i]);
        }
    }
};

struct HostTrace {
    std::string name;
    int n_layers = 0, n_experts = 0, top_k = 0, hidden_dim = 0, n_pairs = 0;
    std::vector<int32_t> rows;
    std::vector<uint8_t> new_req, has_h;
    std::vector<uint16_t> hidden;  // [W * hidden_dim] raw fp16
    std::vector<int64_t> ptr;      // [W + 1]
    std::vector<uint16_t> ids;     // [NNZ]
    std::vector<uint8_t> counts;   // [NNZ]
    std::vector<uint16_t> wsum;    // [NNZ] raw fp16
    int n_windows() const { return (int)rows.size(); }
};

static inline float f16_to_f32_h(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else { int e = -14; while ((mant & 0x400) == 0) { mant <<= 1; --e; } mant &= 0x3ff; out = sign | ((uint32_t)(e+127)<<23) | (mant<<13); }
    } else if (exp == 31) out = sign | 0x7f800000u | (mant << 13);
    else out = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &out, 4); return f;
}
static inline uint16_t f32_to_f16_h(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u, mant = u & 0x7fffffu;
    int exp = (int)((u >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) { if (exp < -10) return (uint16_t)sign; mant |= 0x800000u; int s = 1 - exp; uint32_t h = mant >> (13 + s); return (uint16_t)(sign | h); }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void read_trace_dims(const std::string& path, int& L, int& E, int& C) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    char magic[8]; uint32_t hdr[6];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, kTrcMagic, 8) != 0 ||
        std::fread(hdr, 4, 6, f) != 6 || hdr[0] != 1) {
        std::fprintf(stderr, "bad XXQTRC1 header in %s\n", path.c_str()); std::exit(1);
    }
    std::fclose(f);
    L = (int)hdr[1]; E = (int)hdr[2]; C = (int)hdr[4];
}

static HostTrace load_xxqtrc(const std::string& name, const std::string& path, int group_rows, bool keep_wsum = true) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    char magic[8]; uint32_t hdr[6];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, kTrcMagic, 8) != 0 ||
        std::fread(hdr, 4, 6, fp) != 6 || hdr[0] != 1) {
        std::fprintf(stderr, "bad XXQTRC1 header in %s\n", path.c_str()); std::exit(1);
    }
    HostTrace tr;
    tr.name = name;
    tr.n_layers = (int)hdr[1]; tr.n_experts = (int)hdr[2];
    tr.top_k = (int)hdr[3]; tr.hidden_dim = (int)hdr[4];
    tr.n_pairs = tr.n_layers * tr.n_experts;
    tr.ptr.push_back(0);
    const size_t lk = (size_t)tr.n_layers * (size_t)tr.top_k;

    struct RawRec { int32_t rows, nr, hh; std::vector<uint16_t> h; std::vector<uint8_t> sel; std::vector<uint16_t> rw; };
    auto read_one = [&](RawRec& r) -> bool {
        int32_t rh[4];
        if (std::fread(rh, 4, 4, fp) != 4) return false;
        r.rows = rh[0]; r.nr = rh[2]; r.hh = rh[3];
        r.h.resize((size_t)tr.hidden_dim);
        const size_t ne = (size_t)r.rows * lk;
        r.sel.resize(ne);
        r.rw.resize(ne);
        if (std::fread(r.h.data(), 2, (size_t)tr.hidden_dim, fp) != (size_t)tr.hidden_dim ||
            std::fread(r.sel.data(), 1, ne, fp) != ne ||
            std::fread(r.rw.data(), 2, ne, fp) != ne) return false;
        return true;
    };

    std::vector<int> stamp((size_t)tr.n_pairs, 0);
    std::vector<int> cnt((size_t)tr.n_pairs, 0);
    std::vector<float> ws((size_t)tr.n_pairs, 0.0f);
    std::vector<int> uniq;
    uniq.reserve(1024);
    int cur_stamp = 0;

    RawRec nxt;
    bool have = read_one(nxt);
    std::vector<RawRec> grp;
    while (have) {
        grp.clear();
        grp.push_back(std::move(nxt));
        have = read_one(nxt);
        if (group_rows > 1 && grp[0].rows == 1) {
            while ((int)grp.size() < group_rows && have && nxt.rows == 1 && !nxt.nr) {
                grp.push_back(std::move(nxt));
                have = read_one(nxt);
            }
        }
        int tot_rows = 0;
        if (++cur_stamp <= 0) { std::fill(stamp.begin(), stamp.end(), 0); cur_stamp = 1; }
        uniq.clear();
        for (const auto& g : grp) {
            tot_rows += g.rows;
            for (int row = 0; row < g.rows; ++row) {
                for (int l = 0; l < tr.n_layers; ++l) {
                    const size_t base = (size_t)row * lk + (size_t)l * (size_t)tr.top_k;
                    for (int k = 0; k < tr.top_k; ++k) {
                        const int e = (int)g.sel[base + k];
                        const int p = l * tr.n_experts + e;
                        if (stamp[(size_t)p] != cur_stamp) {
                            stamp[(size_t)p] = cur_stamp;
                            cnt[(size_t)p] = 0;
                            ws[(size_t)p] = 0.0f;
                            uniq.push_back(p);
                        }
                        cnt[(size_t)p]++;
                        ws[(size_t)p] += f16_to_f32_h(g.rw[base + k]);
                    }
                }
            }
        }
        std::sort(uniq.begin(), uniq.end());
        tr.rows.push_back(tot_rows);
        tr.new_req.push_back((uint8_t)(grp.front().nr != 0));
        tr.has_h.push_back((uint8_t)(grp.back().hh != 0));
        tr.hidden.insert(tr.hidden.end(), grp.back().h.begin(), grp.back().h.end());
        for (int p : uniq) {
            tr.ids.push_back((uint16_t)p);
            tr.counts.push_back((uint8_t)std::min(255, cnt[(size_t)p]));
            if (keep_wsum) tr.wsum.push_back(f32_to_f16_h(ws[(size_t)p]));
        }
        tr.ptr.push_back((int64_t)tr.ids.size());
    }
    std::fclose(fp);
    return tr;
}

struct GpuTable {
    int n_windows = 0, n_pairs = 0, ctx_dim = 0;
    int64_t nnz = 0;
    int64_t* ptr = nullptr;
    uint16_t* ids = nullptr;
    uint8_t* counts = nullptr;
    __half* wsum = nullptr;
    __half* hidden = nullptr;
    int32_t* rows = nullptr;
    uint8_t* new_req = nullptr;
    uint8_t* has_h = nullptr;
    int32_t* end = nullptr;
    int32_t* req_start = nullptr;
    float* rank_log = nullptr;
    struct Meta { std::string name; int off, n; };
    std::vector<Meta> meta;

    void upload(const std::vector<HostTrace>& traces, const std::vector<float>& h_rank) {
        n_pairs = traces[0].n_pairs;
        ctx_dim = traces[0].hidden_dim;
        std::vector<int64_t> hp;
        std::vector<uint16_t> hi, hh;
        std::vector<uint8_t> hc, hn, hhh;
        std::vector<uint16_t> hw;
        std::vector<int32_t> hr, hend, hrs;
        int64_t base = 0; int off = 0;
        for (const auto& t : traces) {
            int nw = t.n_windows();
            int cur_rs = off;
            for (int i = 0; i < nw; ++i) {
                if (t.new_req[i]) cur_rs = off + i;
                hp.push_back(t.ptr[i] + base);
                hr.push_back(t.rows[i]);
                hn.push_back(t.new_req[i]);
                hhh.push_back(t.has_h[i]);
                hend.push_back(off + nw);
                hrs.push_back(cur_rs);
            }
            hi.insert(hi.end(), t.ids.begin(), t.ids.end());
            hc.insert(hc.end(), t.counts.begin(), t.counts.end());
            hw.insert(hw.end(), t.wsum.begin(), t.wsum.end());
            hh.insert(hh.end(), t.hidden.begin(), t.hidden.end());
            meta.push_back({t.name, off, nw});
            base += (int64_t)t.ids.size();
            off += nw;
        }
        hp.push_back(base);
        n_windows = off; nnz = base;
        auto up = [](auto*& dst, const auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            ck(cudaMalloc(&dst, std::max<size_t>(1, v.size()) * sizeof(T)), "table malloc");
            if (!v.empty()) ck(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "table h2d");
        };
        up(ptr, hp); up(ids, hi); up(counts, hc);
        ck(cudaMalloc(&wsum, std::max<size_t>(1, hw.size()) * 2), "wsum");
        ck(cudaMemcpy(wsum, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "wsum h2d");
        ck(cudaMalloc(&hidden, std::max<size_t>(1, hh.size()) * 2), "hidden");
        ck(cudaMemcpy(hidden, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice), "hidden h2d");
        up(rows, hr); up(new_req, hn); up(has_h, hhh); up(end, hend); up(req_start, hrs);
        up(rank_log, h_rank);
    }
    void begin_stream(int nw, int64_t nnz_, int P, int C, bool rw) {
        n_pairs = P; ctx_dim = C; n_windows = nw; nnz = nnz_;
        meta.clear();
        size_t nnz_u = (size_t)std::max<int64_t>(1, nnz_);
        ck(cudaMalloc(&ptr, (size_t)(nw + 1) * sizeof(int64_t)), "stream ptr");
        ck(cudaMalloc(&ids, nnz_u * sizeof(uint16_t)), "stream ids");
        ck(cudaMalloc(&counts, nnz_u * sizeof(uint8_t)), "stream counts");
        if (rw) ck(cudaMalloc(&wsum, nnz_u * sizeof(__half)), "stream wsum"); else wsum = nullptr;
        ck(cudaMalloc(&hidden, (size_t)std::max(1, nw) * (size_t)C * 2), "stream hidden");
        ck(cudaMalloc(&rows, (size_t)std::max(1, nw) * sizeof(int32_t)), "stream rows");
        ck(cudaMalloc(&new_req, (size_t)std::max(1, nw)), "stream new_req");
        ck(cudaMalloc(&has_h, (size_t)std::max(1, nw)), "stream has_h");
        ck(cudaMalloc(&end, (size_t)std::max(1, nw) * sizeof(int32_t)), "stream end");
        ck(cudaMalloc(&req_start, (size_t)std::max(1, nw) * sizeof(int32_t)), "stream req_start");
        ck(cudaMalloc(&rank_log, (size_t)P * sizeof(float)), "stream rank_log");
    }
    void upload_chunk(const HostTrace& t, int off, int64_t base, bool rw) {
        int nw = t.n_windows();
        int64_t nnz_t = (int64_t)t.ids.size();
        std::vector<int64_t> hp((size_t)nw + 1);
        for (int i = 0; i < nw; ++i) hp[(size_t)i] = t.ptr[(size_t)i] + base;
        hp[(size_t)nw] = base + nnz_t;
        ck(cudaMemcpy(ptr + off, hp.data(), ((size_t)nw + 1) * sizeof(int64_t), cudaMemcpyHostToDevice), "stream ptr");
        ck(cudaMemcpy(ids + base, t.ids.data(), (size_t)nnz_t * sizeof(uint16_t), cudaMemcpyHostToDevice), "stream ids");
        ck(cudaMemcpy(counts + base, t.counts.data(), (size_t)nnz_t * sizeof(uint8_t), cudaMemcpyHostToDevice), "stream counts");
        if (rw && nnz_t > 0)
            ck(cudaMemcpy(wsum + base, t.wsum.data(), (size_t)nnz_t * sizeof(__half), cudaMemcpyHostToDevice), "stream wsum");
        if (nw > 0)
            ck(cudaMemcpy(hidden + (size_t)off * (size_t)ctx_dim, t.hidden.data(), (size_t)nw * (size_t)ctx_dim * 2, cudaMemcpyHostToDevice), "stream hidden");
        ck(cudaMemcpy(rows + off, t.rows.data(), (size_t)nw * sizeof(int32_t), cudaMemcpyHostToDevice), "stream rows");
        ck(cudaMemcpy(new_req + off, t.new_req.data(), (size_t)nw, cudaMemcpyHostToDevice), "stream newreq");
        ck(cudaMemcpy(has_h + off, t.has_h.data(), (size_t)nw, cudaMemcpyHostToDevice), "stream hash");
        std::vector<int32_t> hend((size_t)nw), hrs((size_t)nw);
        int cur_rs = off;
        for (int i = 0; i < nw; ++i) {
            if (t.new_req[(size_t)i]) cur_rs = off + i;
            hend[(size_t)i] = off + nw;
            hrs[(size_t)i] = cur_rs;
        }
        if (nw > 0) {
            ck(cudaMemcpy(end + off, hend.data(), (size_t)nw * sizeof(int32_t), cudaMemcpyHostToDevice), "stream end");
            ck(cudaMemcpy(req_start + off, hrs.data(), (size_t)nw * sizeof(int32_t), cudaMemcpyHostToDevice), "stream req");
        }
        meta.push_back({t.name, off, nw});
    }
    void upload_rank(const std::vector<float>& h_rank) {
        ck(cudaMemcpy(rank_log, h_rank.data(), h_rank.size() * sizeof(float), cudaMemcpyHostToDevice), "stream rank");
    }
    void free_all() {
        for (void* p : {(void*)ptr,(void*)ids,(void*)counts,(void*)wsum,(void*)hidden,
                        (void*)rows,(void*)new_req,(void*)has_h,(void*)end,(void*)req_start,(void*)rank_log})
            if (p) cudaFree(p);
    }
};

// ---------------- CUDA kernels ----------------

__global__ void k_alpha_from_theta(const float* theta, int L, int E, float* alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L * kNEma) return;
    int l = i / kNEma, k = i % kNEma;
    float hl = fminf(fmaxf(expf(theta[i]), kHlMin), kHlMax);
    float a = 1.0f - powf(0.5f, 1.0f / hl);
    for (int e = 0; e < E; ++e) alpha[(l * E + e) * kNEma + k] = a;
}

__global__ void k_reset_streams(
    int S, int P, int C, const uint8_t* mask,
    float* ema, float* ema_g, float* rw_ema, float* rw_g,
    int32_t* last_use, float* share, float* last_rw, int32_t* clock_s,
    float* topic_avg, float* topic_shift) {
    int s = blockIdx.y;
    if (!mask[s]) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < P * kNEma) {
        int o = s * P * kNEma + idx;
        ema[o] = 0.0f;
        if (ema_g) ema_g[o] = 0.0f;
        if (rw_ema) rw_ema[o] = 0.0f;
        if (rw_g) rw_g[o] = 0.0f;
    }
    if (idx < P) {
        int o = s * P + idx;
        last_use[o] = -1; share[o] = 0.0f;
        if (last_rw) last_rw[o] = 0.0f;
    }
    if (idx < kNTopic * C) topic_avg[s * kNTopic * C + idx] = 0.0f;
    if (idx < kNTopic) topic_shift[s * kNTopic + idx] = 0.0f;
    if (idx == 0) clock_s[s] = -1;
}

__global__ void k_decay_hist(
    int S, int P, const int32_t* t_arr, const uint8_t* active, const float* alpha,
    float* ema, float* ema_g, float* rw_ema, float* rw_g, float* share, float* last_rw,
    int32_t* clock_s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = S * P;
    if (i >= tot) return;
    int s = i / P, p = i % P;
    if (!active[s]) return;
    share[i] = 0.0f;
    if (last_rw) last_rw[i] = 0.0f;
    if (p == 0) clock_s[s] = t_arr[s];
    int eb = i * kNEma, ab = p * kNEma;
    for (int k = 0; k < kNEma; ++k) {
        float a = alpha[ab + k];
        float e = ema[eb + k];
        if (ema_g) ema_g[eb + k] = (1.0f - a) * ema_g[eb + k] - e;
        ema[eb + k] = (1.0f - a) * e;
        if (rw_ema) {
            float re = rw_ema[eb + k];
            if (rw_g) rw_g[eb + k] = (1.0f - a) * rw_g[eb + k] - re;
            rw_ema[eb + k] = (1.0f - a) * re;
        }
    }
}

__global__ void k_scatter_hist(
    int S, int P, int n_win, const int32_t* t_arr, const uint8_t* active,
    const int64_t* ptr, const uint16_t* ids, const uint8_t* counts, const __half* wsum,
    const int32_t* rows, const float* alpha,
    float* ema, float* ema_g, float* rw_ema, float* rw_g,
    int32_t* last_use, float* share, float* last_rw) {
    int s = blockIdx.x;
    if (!active[s]) return;
    int t = t_arr[s];
    if (t < 0 || t >= n_win) return;
    int64_t a = ptr[t], b = ptr[t + 1];
    float inv_r = rows[t] > 0 ? 1.0f / (float)rows[t] : 0.0f;
    for (int64_t q = a + threadIdx.x; q < b; q += blockDim.x) {
        int p = (int)ids[q];
        int i = s * P + p;
        int eb = i * kNEma, ab = p * kNEma;
        float rwv = rw_ema ? (__half2float(wsum[q]) * inv_r) : 0.0f;
        for (int k = 0; k < kNEma; ++k) {
            float al = alpha[ab + k];
            ema[eb + k] += al;
            if (ema_g) ema_g[eb + k] += 1.0f;
            if (rw_ema) {
                rw_ema[eb + k] += al * rwv;
                if (rw_g) rw_g[eb + k] += rwv;
            }
        }
        last_use[i] = t;
        share[i] = (float)counts[q] * inv_r;
        if (last_rw) last_rw[i] = rwv;
    }
}

__global__ void k_standardize_and_topic(
    int S, int C, const int32_t* t_arr, const uint8_t* active,
    const __half* hidden_tbl, const uint8_t* has_h_tbl, const float* topic_step,
    float* ctx_out, float* topic_avg, float* topic_shift) {
    int s = blockIdx.x;
    __shared__ float ssum[256], ssum2[256];
    int tid = threadIdx.x;
    int t = t_arr[s];
    bool act = active[s] != 0;
    bool hh = act && (has_h_tbl[t] != 0);
    float* co = ctx_out + s * C;
    if (!hh) {
        if (act) {
            for (int d = tid; d < C; d += blockDim.x) co[d] = 0.0f;
            if (tid < kNTopic) topic_shift[s * kNTopic + tid] = 0.0f;
        }
        return;
    }
    const __half* src = hidden_tbl + (int64_t)t * C;
    float ls = 0.0f, ls2 = 0.0f;
    for (int d = tid; d < C; d += blockDim.x) {
        float v = __half2float(src[d]);
        ls += v; ls2 += v * v;
    }
    ssum[tid] = ls; ssum2[tid] = ls2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { ssum[tid] += ssum[tid + off]; ssum2[tid] += ssum2[tid + off]; }
        __syncthreads();
    }
    float mean = ssum[0] / (float)C;
    float var = fmaxf(0.0f, ssum2[0] / (float)C - mean * mean);
    float inv_std = 1.0f / fmaxf(sqrtf(var), 1e-6f);
    float cn2 = 0.0f;
    for (int d = tid; d < C; d += blockDim.x) {
        float z = (__half2float(src[d]) - mean) * inv_std;
        co[d] = z; cn2 += z * z;
    }
    ssum[tid] = cn2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) ssum[tid] += ssum[tid + off];
        __syncthreads();
    }
    float cnorm = sqrtf(ssum[0]);
    for (int k = 0; k < kNTopic; ++k) {
        float* avg = topic_avg + (s * kNTopic + k) * C;
        float an2 = 0.0f, dot = 0.0f;
        for (int d = tid; d < C; d += blockDim.x) {
            float a = avg[d], c = co[d];
            an2 += a * a; dot += a * c;
        }
        ssum[tid] = an2; ssum2[tid] = dot;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) { ssum[tid] += ssum[tid + off]; ssum2[tid] += ssum2[tid + off]; }
            __syncthreads();
        }
        if (tid == 0) {
            float denom = sqrtf(ssum[0]) * cnorm;
            topic_shift[s * kNTopic + k] = (denom > 1e-12f) ? (1.0f - ssum2[0] / denom) : 0.0f;
        }
        float st = topic_step[k];
        for (int d = tid; d < C; d += blockDim.x) avg[d] += st * (co[d] - avg[d]);
        __syncthreads();
    }
}

__global__ void k_make_ctx_shared(
    int S, int C, const int32_t* t_arr, const __half* hidden_tbl, const uint8_t* has_h_tbl,
    const float* topic_shift, const uint8_t* new_req, const int32_t* req_start,
    float* ctx_out, float* shared_out) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int t = t_arr[s];
    if (tid < kNTopic) shared_out[s * (kNTopic + 2) + tid] = topic_shift[s * kNTopic + tid];
    if (tid == 0) {
        shared_out[s * (kNTopic + 2) + kNTopic] = new_req[t] ? 1.0f : 0.0f;
        int age = min(kReqAgeCap, max(0, t - req_start[t]));
        shared_out[s * (kNTopic + 2) + kNTopic + 1] = log1pf((float)age);
    }
    float* co = ctx_out + s * C;
    if (!has_h_tbl[t]) {
        for (int d = tid; d < C; d += blockDim.x) co[d] = 0.0f;
        return;
    }
    __shared__ float ssum[256], ssum2[256];
    const __half* src = hidden_tbl + (int64_t)t * C;
    float ls = 0.0f, ls2 = 0.0f;
    for (int d = tid; d < C; d += blockDim.x) { float v = __half2float(src[d]); ls += v; ls2 += v * v; }
    ssum[tid] = ls; ssum2[tid] = ls2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { ssum[tid] += ssum[tid + off]; ssum2[tid] += ssum2[tid + off]; }
        __syncthreads();
    }
    float mean = ssum[0] / (float)C;
    float inv_std = 1.0f / fmaxf(sqrtf(fmaxf(0.0f, ssum2[0] / (float)C - mean * mean)), 1e-6f);
    for (int d = tid; d < C; d += blockDim.x) co[d] = (__half2float(src[d]) - mean) * inv_std;
}

__global__ void k_build_targets(
    int S, int P, int n_win, const int32_t* t_arr, const int32_t* end_tbl, const uint8_t* usable,
    const int64_t* ptr, const uint16_t* ids, float* tgt, uint8_t* valid) {
    int s = blockIdx.x;
    int t = t_arr[s];
    int e_lim = end_tbl[t];
    if (threadIdx.x < kNRanges) {
        constexpr int rs[4] = {1, 2, 5, 17};
        constexpr int rl[4] = {1, 3, 12, 48};
        int r = threadIdx.x;
        int end_r = t + rs[r] + rl[r];
        valid[s * kNRanges + r] = (usable[s] && end_r <= e_lim) ? 1 : 0;
    }
    __syncthreads();
    constexpr int rs[4] = {1, 2, 5, 17};
    constexpr float rl[4] = {1.0f, 3.0f, 12.0f, 48.0f};
    for (int r = 0; r < kNRanges; ++r) {
        if (!valid[s * kNRanges + r]) continue;
        int lo = t + rs[r];
        int hi = lo + (int)rl[r];
        int64_t a = ptr[lo], b = ptr[min(hi, n_win)];
        float inc = 1.0f / rl[r];
        for (int64_t q = a + threadIdx.x; q < b; q += blockDim.x) {
            int p = (int)ids[q];
            atomicAdd(&tgt[(s * P + p) * kNRanges + r], inc);
        }
    }
}

// dirs[s, r, d] = sum_c ctx[s, c] * U[r, c, d]
__global__ void k_dirs_fwd(int S, int C, int D, const float* ctx, const float* U, float* dirs) {
    int s = blockIdx.x, r = blockIdx.y;
    int d = threadIdx.x;
    if (d >= D) return;
    const float* cs = ctx + s * C;
    const float* Ur = U + r * C * D;
    float acc = 0.0f;
    for (int c = 0; c < C; ++c) acc += cs[c] * Ur[c * D + d];
    dirs[(s * kNRanges + r) * D + d] = acc;
}

__global__ void k_dirs_bwd_U(int S, int C, int D, const float* ctx, const float* d_dirs, float* gU) {
    int r = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * D) return;
    int c = idx / D, d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc += ctx[s * C + c] * d_dirs[(s * kNRanges + r) * D + d];
    gU[r * C * D + idx] += acc;
}

// Route co-occurrence context: rd[s, r, d] = sum_p w(s,p,r) * R[p,d],
// w(s,p,r) = sum_k mix[r,k]*ema[s,p,k] + mix[r,kNEma]*share[s,p].
__global__ void k_route_dirs_fwd(int S, int P, int D, const float* ema, const float* share,
                                 const float* mix, const float* R, float* rd) {
    int s = blockIdx.x, r = blockIdx.y;
    int d = threadIdx.x;
    if (d >= D) return;
    const float* mrow = mix + r * kRouteMix;
    const float* es = ema + (size_t)s * P * kNEma;
    const float* shs = share + (size_t)s * P;
    float acc = 0.0f;
    for (int p = 0; p < P; ++p) {
        const float* ep = es + (size_t)p * kNEma;
        float w = mrow[kNEma] * shs[p];
        for (int k = 0; k < kNEma; ++k) w += mrow[k] * ep[k];
        acc += w * R[(size_t)p * D + d];
    }
    rd[(s * kNRanges + r) * D + d] = acc;
}

__global__ void k_route_dirs_bwd_R(int S, int P, int D, const float* ema, const float* share,
                                   const float* mix, const float* d_rd, float* gR) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P * D) return;
    int p = idx / D, d = idx % D;
    float acc = 0.0f;
    for (int r = 0; r < kNRanges; ++r) {
        const float* mrow = mix + r * kRouteMix;
        for (int s = 0; s < S; ++s) {
            const float* ep = ema + ((size_t)s * P + p) * kNEma;
            float w = mrow[kNEma] * share[(size_t)s * P + p];
            for (int k = 0; k < kNEma; ++k) w += mrow[k] * ep[k];
            acc += w * d_rd[(s * kNRanges + r) * D + d];
        }
    }
    gR[idx] += acc;
}

__global__ void k_route_dirs_bwd_mix(int S, int P, int D, const float* ema, const float* share,
                                     const float* R, const float* d_rd, float* gmix) {
    int s = blockIdx.x, r = blockIdx.y;
    __shared__ float acc[kRouteMix];
    int tid = threadIdx.x;
    if (tid < kRouteMix) acc[tid] = 0.0f;
    __syncthreads();
    const float* drd = d_rd + (s * kNRanges + r) * D;
    for (int p = tid; p < P; p += blockDim.x) {
        float dot = 0.0f;
        const float* rp = R + (size_t)p * D;
        for (int d = 0; d < D; ++d) dot += drd[d] * rp[d];
        const float* ep = ema + ((size_t)s * P + p) * kNEma;
        for (int k = 0; k < kNEma; ++k) atomicAdd(&acc[k], dot * ep[k]);
        atomicAdd(&acc[kNEma], dot * share[(size_t)s * P + p]);
    }
    __syncthreads();
    if (tid < kRouteMix) atomicAdd(&gmix[r * kRouteMix + tid], acc[tid]);
}

// FiLM fwd: f1_h = relu(ctx @ W1^T + b1), fg = f1_h @ W2^T + b2
__global__ void k_film_fwd(int S, int C, int W, const float* ctx, const float* W1, const float* b1,
                           const float* W2, const float* b2, float* f1_h, float* fg) {
    int s = blockIdx.x;
    int o = threadIdx.x;
    if (o < W) {
        const float* cs = ctx + s * C;
        const float* r = W1 + o * C;
        float acc = b1[o];
        for (int c = 0; c < C; ++c) acc += cs[c] * r[c];
        f1_h[s * W + o] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();
    for (int k = o; k < 2 * W; k += blockDim.x) {
        const float* h = f1_h + s * W;
        const float* r = W2 + k * W;
        float acc = b2[k];
        for (int i = 0; i < W; ++i) acc += h[i] * r[i];
        fg[s * 2 * W + k] = acc;
    }
}

__global__ void k_film_bwd(int S, int C, int W, const float* ctx, const float* f1_h,
                           const float* W2, const float* dfg,
                           float* gW1, float* gb1, float* gW2, float* gb2) {
    // Accumulate gW2/gb2 and df1 (simple per-element; W<=128 so super cheap).
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < 2 * W) {
        float db = 0.0f;
        for (int s = 0; s < S; ++s) db += dfg[s * 2 * W + o];
        gb2[o] += db;
        for (int i = 0; i < W; ++i) {
            float g = 0.0f;
            for (int s = 0; s < S; ++s) g += dfg[s * 2 * W + o] * f1_h[s * W + i];
            gW2[o * W + i] += g;
        }
    }
    if (o < W) {
        float db1 = 0.0f;
        for (int s = 0; s < S; ++s) {
            float df = 0.0f;
            if (f1_h[s * W + o] > 0.0f) {
                for (int k = 0; k < 2 * W; ++k) df += dfg[s * 2 * W + k] * W2[k * W + o];
            }
            db1 += df;
        }
        gb1[o] += db1;
        for (int c = 0; c < C; ++c) {
            float g = 0.0f;
            for (int s = 0; s < S; ++s) {
                if (f1_h[s * W + o] <= 0.0f) continue;
                float df = 0.0f;
                for (int k = 0; k < 2 * W; ++k) df += dfg[s * 2 * W + k] * W2[k * W + o];
                g += df * ctx[s * C + c];
            }
            gW1[o * C + c] += g;
        }
    }
}

// Fused forward over (s, p): bilinear skip + MLP + FiLM + BCE loss accumulation.
__global__ void k_pair_fwd(
    int S, int P, int E, int D, int W, int mlp_in, int use_rw,
    const float* ema, const float* rw_ema, const int32_t* last_use, const float* share,
    const float* last_rw, const int32_t* clock_s, const float* rank_log,
    const float* shared_in, const float* dirs, const float* route_dirs, int use_route,
    const float* Em, const float* bm,
    const float* fg, const float* M0, const float* mb0, const float* M2, const float* mb2,
    const float* M4, const float* mb4,
    const float* tgt, const uint8_t* valid, const float* rw_w, float inv_denom,
    float* z0_buf, float* h0_buf, float* h1_buf, float* dlogits_buf,
    float* loss_sums, float* loss_cnts, float* d_dirs_out, int need_bwd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * P) return;
    int s = idx / P, p = idx % P;
    const float* Ep = Em + p * D;
    float sc[4];
    for (int r = 0; r < 4; ++r) {
        const float* dr = dirs + (s * 4 + r) * D;
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += Ep[d] * dr[d];
        if (use_route) {
            const float* rr = route_dirs + (s * 4 + r) * D;
            for (int d = 0; d < D; ++d) a += Ep[d] * rr[d];
        }
        sc[r] = a;
    }
    float x[kMaxMlpIn];
    int eb = idx * kNEma;
    for (int k = 0; k < kNEma; ++k) x[k] = ema[eb + k];
    int lu = last_use[idx];
    int age = (lu >= 0) ? min(kAgeCap, max(0, clock_s[s] - lu)) : kAgeCap;
    x[kNEma] = log1pf((float)age);
    x[kNEma + 1] = (lu >= 0) ? 0.0f : 1.0f;
    x[kNEma + 2] = share[idx];
    x[kNEma + 3] = rank_log[p];
    int pos = kNEma + 4;
    if (use_rw) {
        for (int k = 0; k < kNEma; ++k) x[pos + k] = rw_ema[eb + k];
        x[pos + kNEma] = last_rw[idx];
        pos += kNEma + 1;
    }
    for (int r = 0; r < 4; ++r) x[pos + r] = sc[r];
    pos += 4;
    const float* sh = shared_in + s * (kNTopic + 2);
    for (int k = 0; k < kNTopic + 2; ++k) x[pos + k] = sh[k];

    const float* scale = fg + s * 2 * W;
    const float* shift = scale + W;
    float h0[kMaxWidth], h1[kMaxWidth];
    for (int o = 0; o < W; ++o) {
        const float* row = M0 + o * mlp_in;
        float z = mb0[o];
        for (int j = 0; j < mlp_in; ++j) z += row[j] * x[j];
        float v = (1.0f + scale[o]) * z + shift[o];
        float a = v > 0.0f ? v : 0.0f;
        h0[o] = a;
        if (need_bwd) {
            z0_buf[(size_t)idx * W + o] = z;
            h0_buf[(size_t)idx * W + o] = a;
        }
    }
    for (int o = 0; o < W; ++o) {
        const float* row = M2 + o * W;
        float v = mb2[o];
        for (int j = 0; j < W; ++j) v += row[j] * h0[j];
        float a = v > 0.0f ? v : 0.0f;
        h1[o] = a;
        if (need_bwd) h1_buf[(size_t)idx * W + o] = a;
    }
    const float* bp = bm + p * 4;
    for (int r = 0; r < 4; ++r) {
        const float* row = M4 + r * W;
        float lg = mb4[r] + sc[r] + bp[r];
        for (int j = 0; j < W; ++j) lg += row[j] * h1[j];
        float v = (float)valid[s * 4 + r];
        if (v > 0.0f) {
            float y = tgt[idx * 4 + r];
            float mx = fmaxf(lg, 0.0f);
            float bce = mx - lg * y + log1pf(expf(-fabsf(lg)));
            atomicAdd(&loss_sums[r], bce);
            atomicAdd(&loss_cnts[r], 1.0f);
            if (need_bwd) {
                float pr = 1.0f / (1.0f + expf(-lg));
                dlogits_buf[idx * 4 + r] = (pr - y) * rw_w[r] * inv_denom;
            }
        } else if (need_bwd) {
            dlogits_buf[idx * 4 + r] = 0.0f;
        }
    }
}

// Fused backward over (s, p): computes gradients of all weights + d_dirs + gtheta (via ema_grad).
__global__ void k_pair_bwd(
    int S, int P, int E, int D, int W, int mlp_in, int use_rw,
    const float* ema, const float* ema_g, const float* rw_ema, const float* rw_g,
    const int32_t* last_use, const float* share, const float* last_rw,
    const int32_t* clock_s, const float* rank_log, const float* shared_in,
    const float* dirs, const float* route_dirs, const float* R, const float* route_mix, int use_route,
    const float* Em, const float* fg,
    const float* M0, const float* M2, const float* M4,
    const float* z0_buf, const float* h0_buf, const float* h1_buf, const float* dlogits_buf,
    const float* theta,
    float* gE, float* gb, float* gM0, float* gmb0, float* gM2, float* gmb2,
    float* gM4, float* gmb4, float* dfg, float* d_dirs, float* d_route_dirs, float* gtheta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * P) return;
    int s = idx / P, p = idx % P;
    const float* dl = dlogits_buf + idx * 4;
    if (dl[0] == 0.0f && dl[1] == 0.0f && dl[2] == 0.0f && dl[3] == 0.0f) return;

    const float* Ep = Em + p * D;
    float sc[4];
    for (int r = 0; r < 4; ++r) {
        const float* dr = dirs + (s * 4 + r) * D;
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += Ep[d] * dr[d];
        if (use_route) {
            const float* rr = route_dirs + (s * 4 + r) * D;
            for (int d = 0; d < D; ++d) a += Ep[d] * rr[d];
        }
        sc[r] = a;
    }
    float x[kMaxMlpIn];
    int eb = idx * kNEma;
    for (int k = 0; k < kNEma; ++k) x[k] = ema[eb + k];
    int lu = last_use[idx];
    int age = (lu >= 0) ? min(kAgeCap, max(0, clock_s[s] - lu)) : kAgeCap;
    x[kNEma] = log1pf((float)age);
    x[kNEma + 1] = (lu >= 0) ? 0.0f : 1.0f;
    x[kNEma + 2] = share[idx];
    x[kNEma + 3] = rank_log[p];
    int pos = kNEma + 4;
    if (use_rw) {
        for (int k = 0; k < kNEma; ++k) x[pos + k] = rw_ema[eb + k];
        x[pos + kNEma] = last_rw[idx];
        pos += kNEma + 1;
    }
    int sc_off = pos;
    for (int r = 0; r < 4; ++r) x[pos + r] = sc[r];
    pos += 4;
    const float* sh = shared_in + s * (kNTopic + 2);
    for (int k = 0; k < kNTopic + 2; ++k) x[pos + k] = sh[k];

    const float* h1 = h1_buf + (size_t)idx * W;
    const float* h0 = h0_buf + (size_t)idx * W;
    const float* z0 = z0_buf + (size_t)idx * W;
    const float* scale = fg + s * 2 * W;
    const float* shift = scale + W;

    for (int r = 0; r < 4; ++r) {
        float g = dl[r];
        atomicAdd(&gb[p * 4 + r], g);
        atomicAdd(&gmb4[r], g);
        for (int j = 0; j < W; ++j) atomicAdd(&gM4[r * W + j], g * h1[j]);
    }
    float dh1[kMaxWidth];
    for (int j = 0; j < W; ++j) {
        if (h1[j] <= 0.0f) { dh1[j] = 0.0f; continue; }
        float acc = 0.0f;
        for (int r = 0; r < 4; ++r) acc += dl[r] * M4[r * W + j];
        dh1[j] = acc;
    }
    for (int o = 0; o < W; ++o) {
        float g = dh1[o];
        if (g == 0.0f) continue;
        atomicAdd(&gmb2[o], g);
        for (int j = 0; j < W; ++j) atomicAdd(&gM2[o * W + j], g * h0[j]);
    }
    float dz0[kMaxWidth];
    for (int j = 0; j < W; ++j) {
        float v = (1.0f + scale[j]) * z0[j] + shift[j];
        if (v <= 0.0f) { dz0[j] = 0.0f; continue; }
        float dh = 0.0f;
        for (int o = 0; o < W; ++o) dh += dh1[o] * M2[o * W + j];
        atomicAdd(&dfg[s * 2 * W + j], dh * z0[j]);
        atomicAdd(&dfg[s * 2 * W + W + j], dh);
        dz0[j] = dh * (1.0f + scale[j]);
    }
    float dx_ema[kNEma] = {}, dx_rwema[kNEma] = {}, dx_sc[4] = {};
    for (int o = 0; o < W; ++o) {
        float g = dz0[o];
        if (g == 0.0f) continue;
        atomicAdd(&gmb0[o], g);
        const float* row = M0 + o * mlp_in;
        for (int j = 0; j < mlp_in; ++j) atomicAdd(&gM0[o * mlp_in + j], g * x[j]);
        for (int k = 0; k < kNEma; ++k) dx_ema[k] += g * row[k];
        if (use_rw) {
            for (int k = 0; k < kNEma; ++k) dx_rwema[k] += g * row[kNEma + 4 + k];
        }
        for (int r = 0; r < 4; ++r) dx_sc[r] += g * row[sc_off + r];
    }
    // Bilinear skip + MLP score input gradients.
    float dot_er = 0.0f;
    if (use_route) {
        for (int d = 0; d < D; ++d) dot_er += Ep[d] * R[p * D + d];
    }
    for (int r = 0; r < 4; ++r) {
        float gs = dl[r] + dx_sc[r];
        const float* dr = dirs + (s * 4 + r) * D;
        for (int d = 0; d < D; ++d) {
            float ge = gs * dr[d];
            atomicAdd(&d_dirs[(s * 4 + r) * D + d], gs * Ep[d]);
            if (use_route) {
                const float* rr = route_dirs + (s * 4 + r) * D;
                ge += gs * rr[d];
                atomicAdd(&d_route_dirs[(s * 4 + r) * D + d], gs * Ep[d]);
            }
            atomicAdd(&gE[p * D + d], ge);
        }
        if (use_route) {
            for (int k = 0; k < kNEma; ++k)
                dx_ema[k] += gs * route_mix[r * kRouteMix + k] * dot_er;
        }
    }
    // Half-life theta gradient through exact ema_grad / rw_grad.
    int l = p / E;
    for (int k = 0; k < kNEma; ++k) {
        float th = theta[l * kNEma + k];
        float hl = expf(th);
        if (hl <= kHlMin || hl >= kHlMax) continue;
        // a = 1 - 0.5^(1/hl) = 1 - exp(ln(0.5)/hl), hl = exp(theta) => da/dtheta = 0.5^(1/hl) * ln(0.5) / hl < 0
        float da_dth = powf(0.5f, 1.0f / hl) * (-0.69314718f) / hl;
        float g_a = dx_ema[k] * ema_g[eb + k] + (use_rw ? dx_rwema[k] * rw_g[eb + k] : 0.0f);
        atomicAdd(&gtheta[l * kNEma + k], g_a * da_dth);
    }
}

__global__ void k_sum_sq(int n, const float* g, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? g[i] * g[i] : 0.0f;
    atomicAdd(out, v);
}

__global__ void k_adamw(int n, float* p, const float* g, float* m, float* v,
                        float lr, float wd, float b1, float b2, float bc1, float bc2, float gscale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float mh = mi / bc1, vh = vi / bc2;
    p[i] = p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + 1e-8f);
}

struct Param {
    std::string name;
    std::vector<uint32_t> shape;
    size_t count = 0;
    float wd = 1e-4f;
    float *d = nullptr, *g = nullptr, *m = nullptr, *v = nullptr;
};

static Param make_param(const std::string& name, std::vector<uint32_t> shape,
                        const std::vector<float>& init, float wd = 1e-4f) {
    Param p; p.name = name; p.shape = std::move(shape); p.count = init.size(); p.wd = wd;
    ck(cudaMalloc(&p.d, p.count * 4), name.c_str());
    ck(cudaMalloc(&p.g, p.count * 4), name.c_str());
    ck(cudaMalloc(&p.m, p.count * 4), name.c_str());
    ck(cudaMalloc(&p.v, p.count * 4), name.c_str());
    ck(cudaMemcpy(p.d, init.data(), p.count * 4, cudaMemcpyHostToDevice), name.c_str());
    ck(cudaMemset(p.g, 0, p.count * 4), name.c_str());
    ck(cudaMemset(p.m, 0, p.count * 4), name.c_str());
    ck(cudaMemset(p.v, 0, p.count * 4), name.c_str());
    return p;
}

static void write_xxqf1(const std::string& path, int L, int E, int C, int D, int W, bool use_rw,
                        bool use_route, const std::vector<Param*>& params,
                        const std::vector<float>& rank_log) {
    std::vector<uint8_t> payload;
    auto push_bytes = [&](const void* ptr, size_t n) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        payload.insert(payload.end(), b, b + n);
    };
    uint32_t flags = (use_rw ? 1u : 0u) | (use_route ? 2u : 0u);
    uint32_t version = use_route ? 3u : kModelVersion;
    uint32_t n_tensors = (uint32_t)params.size() + 2;
    uint32_t u_hdr[8] = {version, (uint32_t)L, (uint32_t)E, (uint32_t)C, (uint32_t)D,
                         (uint32_t)W, (uint32_t)kNTopic, flags};
    float f_hdr[6] = {kHlMin, kHlMax, 1.0f, 0.25f, 0.05f, 0.0f};
    push_bytes(u_hdr, sizeof(u_hdr));
    push_bytes(f_hdr, sizeof(f_hdr));
    push_bytes(&n_tensors, 4);

    auto push_tensor = [&](const std::string& name, const std::vector<uint32_t>& sh, const float* data, size_t cnt) {
        uint16_t nlen = (uint16_t)name.size();
        uint8_t ndim = (uint8_t)sh.size(), dt = 0;
        push_bytes(&nlen, 2); push_bytes(&ndim, 1); push_bytes(&dt, 1);
        push_bytes(name.data(), name.size());
        push_bytes(sh.data(), sh.size() * 4);
        push_bytes(data, cnt * 4);
    };

    for (const Param* p : params) {
        std::vector<float> host(p->count);
        ck(cudaMemcpy(host.data(), p->d, p->count * 4, cudaMemcpyDeviceToHost), "save d2h");
        push_tensor(p->name, p->shape, host.data(), p->count);
    }
    push_tensor("rank_log", {(uint32_t)(L * E)}, rank_log.data(), rank_log.size());
    std::vector<float> thls(kTopicHalfLives, kTopicHalfLives + kNTopic);
    push_tensor("topic_hls", {(uint32_t)kNTopic}, thls.data(), thls.size());

    Sha256 sha; sha.update(payload.data(), payload.size());
    uint8_t digest[32]; sha.finish(digest);
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "ERROR: cannot open %s for writing\n", path.c_str());
        std::exit(1);
    }
    out.write(kModelMagic, 8);
    out.write(reinterpret_cast<const char*>(digest), 32);
    out.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
    out.close();
    if (!out) {
        std::fprintf(stderr, "ERROR: failed writing %s\n", path.c_str());
        std::exit(1);
    }
}

static void load_xxqf2_init(const std::string& path, const std::vector<Param*>& params) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open --init %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)sz);
    if (sz < 100 || std::memcmp(buf.data(), kModelMagic, 8) != 0) {
        std::fprintf(stderr, "bad --init magic in %s\n", path.c_str()); std::exit(1);
    }
    size_t pos = 40;
    uint32_t u_hdr[8]; float f_hdr[6]; uint32_t n_t = 0;
    std::memcpy(u_hdr, buf.data() + pos, sizeof(u_hdr)); pos += sizeof(u_hdr);
    std::memcpy(f_hdr, buf.data() + pos, sizeof(f_hdr)); pos += sizeof(f_hdr);
    std::memcpy(&n_t, buf.data() + pos, 4); pos += 4;
    if (u_hdr[0] != 2 && u_hdr[0] != 3) { std::fprintf(stderr, "bad --init version %u\n", u_hdr[0]); std::exit(1); }
    for (uint32_t i = 0; i < n_t; ++i) {
        uint16_t nlen; uint8_t ndim;
        std::memcpy(&nlen, buf.data() + pos, 2); ndim = buf[pos + 2]; pos += 4;
        std::string name(reinterpret_cast<const char*>(buf.data() + pos), nlen); pos += nlen;
        size_t cnt = 1;
        std::vector<uint32_t> hm(ndim);
        for (uint8_t d = 0; d < ndim; ++d) {
            uint32_t s; std::memcpy(&s, buf.data() + pos, 4); pos += 4; cnt *= s; hm[d] = s;
        }
        for (Param* p : params) {
            if (p->name != name) continue;
            if (p->count == cnt) {
                ck(cudaMemcpy(p->d, buf.data() + pos, cnt * 4, cudaMemcpyHostToDevice), "init h2d");
            } else if ((int)p->shape.size() == (int)ndim) {
                // Copy the overlapping prefix along the last dimension (widening embed dim).
                bool prefix_ok = true;
                for (int d = 0; d + 1 < ndim; ++d)
                    if (p->shape[d] != hm[d]) prefix_ok = false;
                if (prefix_ok && ndim >= 2) {
                    size_t old_last = hm[ndim - 1], new_last = p->shape[ndim - 1];
                    size_t copy_last = std::min(old_last, new_last);
                    size_t rows = cnt / (old_last ? old_last : 1);
                    if (old_last > 0 && rows * new_last == p->count) {
                        std::vector<float> tmp(p->count, 0.0f);
                        const float* od = reinterpret_cast<const float*>(buf.data() + pos);
                        for (size_t r = 0; r < rows; ++r)
                            for (size_t c = 0; c < copy_last; ++c)
                                tmp[r * new_last + c] = od[r * old_last + c];
                        ck(cudaMemcpy(p->d, tmp.data(), p->count * 4, cudaMemcpyHostToDevice), "init h2d widened");
                    }
                }
            }
        }
        pos += cnt * 4;
    }
    std::printf("loaded --init weights from %s\n", path.c_str());
}

static std::vector<float> rand_init(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

static std::pair<std::string, std::pair<std::string, int>> parse_spec(const std::string& s) {
    size_t c1 = s.find(':');
    size_t c2 = s.find(':', c1 + 1);
    std::string name = s.substr(0, c1);
    std::string path = (c2 == std::string::npos) ? s.substr(c1 + 1) : s.substr(c1 + 1, c2 - c1 - 1);
    int grp = (c2 == std::string::npos) ? 1 : std::atoi(s.substr(c2 + 1).c_str());
    return {name, {path, std::max(1, grp)}};
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> train_specs;
    std::string val_path, out_path, init_path, weights_str;
    int steps = 6000, S = 16, warm = 192, seg_len = 768, decide_every = 4;
    int D = 64, W = 64, eval_every = 500, seed = 0, val_step = 8;
    bool use_rw = false;
    bool use_route = false;
    float lr = 1.5e-3f;
    float rw_w_h[4] = {0.25f, 0.25f, 1.0f, 1.0f};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--train") { while (i + 1 < argc && argv[i+1][0] != '-') train_specs.push_back(argv[++i]); }
        else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--init" && i + 1 < argc) init_path = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_str = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--streams" && i + 1 < argc) S = std::atoi(argv[++i]);
        else if (a == "--warm" && i + 1 < argc) warm = std::atoi(argv[++i]);
        else if (a == "--seg-len" && i + 1 < argc) seg_len = std::atoi(argv[++i]);
        else if (a == "--decide-every" && i + 1 < argc) decide_every = std::atoi(argv[++i]);
        else if (a == "--embed-dim" && i + 1 < argc) D = std::atoi(argv[++i]);
        else if (a == "--width" && i + 1 < argc) W = std::atoi(argv[++i]);
        else if (a == "--use-rw") use_rw = true;
        else if (a == "--use-route") use_route = true;
        else if (a == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
        else if (a == "--eval-every" && i + 1 < argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--range-weights" && i + 1 < argc) {
            std::sscanf(argv[++i], "%f,%f,%f,%f", &rw_w_h[0], &rw_w_h[1], &rw_w_h[2], &rw_w_h[3]);
        }
    }
    if (train_specs.empty() || val_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: %s --train NAME:PATH[:GRP]... --val PATH --out PATH\n", argv[0]);
        return 2;
    }
    if (W > kMaxWidth) { std::fprintf(stderr, "width > %d\n", kMaxWidth); return 2; }

    struct TrainSpec { std::string name, path; int grp; };
    std::vector<TrainSpec> specs;
    specs.reserve(train_specs.size());
    for (const auto& sp : train_specs) {
        auto [name, pg] = parse_spec(sp);
        specs.push_back({name, pg.first, pg.second});
    }
    int L = 0, E = 0, C = 0;
    read_trace_dims(specs[0].path, L, E, C);
    const int P = L * E;
    // Pass 1: per-trace streaming load -> popularity counts + total sizes; only one HostTrace alive.
    std::vector<int> order((size_t)P);
    std::vector<double> pop((size_t)P, 0.0);
    int total_w = 0; int64_t total_nnz = 0;
    for (const auto& sp : specs) {
        auto t = load_xxqtrc(sp.name, sp.path, sp.grp, use_rw);
        if (t.n_layers != L || t.n_experts != E || t.hidden_dim != C) {
            std::fprintf(stderr, "trace dimension mismatch in %s\n", sp.path.c_str()); std::exit(1);
        }
        total_w += t.n_windows(); total_nnz += (int64_t)t.ids.size();
        for (size_t i = 0; i < t.ids.size(); ++i) pop[(size_t)t.ids[i]] += t.counts[i];
        std::fprintf(stderr, "scanned train %s: %d windows, %zu nnz (group=%d)\n", sp.name.c_str(), t.n_windows(), t.ids.size(), sp.grp);
    }
    const int n_pair_feat = kNEma + 4 + (use_rw ? kNEma + 1 : 0);
    const int n_own = n_pair_feat + kNRanges;
    const int mlp_in = n_own + kNTopic + 2;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pop[a] > pop[b]; });
    std::vector<float> rank_log((size_t)P);
    for (int r = 0; r < P; ++r) rank_log[(size_t)order[(size_t)r]] = std::log1p((float)r);

    GpuTable tr_tab, va_tab;
    tr_tab.begin_stream(total_w, total_nnz, P, C, use_rw);
    int off_cur = 0; int64_t base_cur = 0;
    // Pass 2: upload each trace into preallocated device table, freeing host trace after each.
    for (const auto& sp : specs) {
        auto t = load_xxqtrc(sp.name, sp.path, sp.grp, use_rw);
        tr_tab.upload_chunk(t, off_cur, base_cur, use_rw);
        std::fprintf(stderr, "uploaded train %s: %d windows, %zu nnz (group=%d)\n", sp.name.c_str(), t.n_windows(), t.ids.size(), sp.grp);
        off_cur += t.n_windows(); base_cur += (int64_t)t.ids.size();
    }
    tr_tab.upload_rank(rank_log);
    HostTrace val_host = load_xxqtrc("val", val_path, 1);
    std::printf("loaded val: %d windows, %zu nnz\n", val_host.n_windows(), val_host.ids.size());
    std::fflush(stdout);
    va_tab.upload({val_host}, rank_log);

    std::mt19937 rng((uint32_t)seed + 1337u);
    auto u_xavier = std::sqrt(6.0f / (float)(kNRanges * C + D));
    std::uniform_real_distribution<float> ud(-u_xavier, u_xavier);
    std::vector<float> U_init((size_t)kNRanges * C * D);
    for (float& x : U_init) x = ud(rng);
    std::vector<float> th_init((size_t)L * kNEma);
    for (int l = 0; l < L; ++l) for (int k = 0; k < kNEma; ++k) th_init[l * kNEma + k] = std::log(kInitHalfLives[k]);
    auto lin_init = [&](int out_d, int in_d) {
        float lim = 1.0f / std::sqrt((float)in_d);
        std::uniform_real_distribution<float> d(-lim, lim);
        std::vector<float> wv((size_t)out_d * in_d), bv((size_t)out_d);
        for (float& x : wv) x = d(rng);
        for (float& x : bv) x = d(rng);
        return std::make_pair(wv, bv);
    };
    auto [m0w, m0b] = lin_init(W, mlp_in);
    for (int o = 0; o < W; ++o) for (int j = n_own; j < mlp_in; ++j) m0w[o * mlp_in + j] = 0.0f;
    auto [m2w, m2b] = lin_init(W, W);
    auto [m4w, m4b] = lin_init(kNRanges, W);
    auto [f1w, f1b] = lin_init(W, C);
    std::vector<float> f2w((size_t)2 * W * W, 0.0f), f2b((size_t)2 * W, 0.0f);

    Param pE = make_param("E", {(uint32_t)P, (uint32_t)D}, rand_init(rng, (size_t)P * D, 1.0f / std::sqrt((float)D)));
    Param pb = make_param("b", {(uint32_t)P, kNRanges}, std::vector<float>((size_t)P * kNRanges, 0.0f));
    Param pU = make_param("U", {kNRanges, (uint32_t)C, (uint32_t)D}, U_init);
    Param pth = make_param("theta", {(uint32_t)L, kNEma}, th_init, 0.0f);
    Param pM0 = make_param("mlp.0.weight", {(uint32_t)W, (uint32_t)mlp_in}, m0w);
    Param pmb0 = make_param("mlp.0.bias", {(uint32_t)W}, m0b);
    Param pM2 = make_param("mlp.2.weight", {(uint32_t)W, (uint32_t)W}, m2w);
    Param pmb2 = make_param("mlp.2.bias", {(uint32_t)W}, m2b);
    Param pM4 = make_param("mlp.4.weight", {kNRanges, (uint32_t)W}, m4w);
    Param pmb4 = make_param("mlp.4.bias", {kNRanges}, m4b);
    Param pf1w = make_param("film_c1.weight", {(uint32_t)W, (uint32_t)C}, f1w);
    Param pf1b = make_param("film_c1.bias", {(uint32_t)W}, f1b);
    Param pf2w = make_param("film_c2.weight", {(uint32_t)(2 * W), (uint32_t)W}, f2w);
    Param pf2b = make_param("film_c2.bias", {(uint32_t)(2 * W)}, f2b);
    std::vector<Param*> all_params = {&pE,&pb,&pU,&pth,&pM0,&pmb0,&pM2,&pmb2,&pM4,&pmb4,&pf1w,&pf1b,&pf2w,&pf2b};
    Param pR{}, prm{};
    if (use_route) {
        std::vector<float> r_init = rand_init(rng, (size_t)P * D, 1.0f / std::sqrt((float)D));
        pR = make_param("R", {(uint32_t)P, (uint32_t)D}, r_init, 1e-4f);
        std::vector<float> mix_init((size_t)kNRanges * kRouteMix, 0.0f);
        for (int r = 0; r < kNRanges; ++r) {
            // start slightly favouring recent EMAs + current window; training learns the mix
            const float base[kRouteMix] = {0.25f, 0.20f, 0.15f, 0.10f, 0.05f, 0.25f};
            for (int k = 0; k < kRouteMix; ++k) mix_init[r * kRouteMix + k] = base[k];
        }
        prm = make_param("route_mix", {kNRanges, kRouteMix}, mix_init, 1e-4f);
        all_params.push_back(&pR);
        all_params.push_back(&prm);
    }
    if (!init_path.empty()) load_xxqf2_init(init_path, all_params);

    float *d_alpha = nullptr, *d_topic_step = nullptr, *d_rw_w = nullptr;
    ck(cudaMalloc(&d_alpha, (size_t)P * kNEma * 4), "alpha");
    std::vector<float> h_ts(kNTopic);
    for (int k = 0; k < kNTopic; ++k) h_ts[k] = (float)(1.0 - std::pow(0.5, 1.0 / kTopicHalfLives[k]));
    ck(cudaMalloc(&d_topic_step, kNTopic * 4), "ts");
    ck(cudaMemcpy(d_topic_step, h_ts.data(), kNTopic * 4, cudaMemcpyHostToDevice), "ts h2d");
    ck(cudaMalloc(&d_rw_w, 4 * 4), "rw_w");
    ck(cudaMemcpy(d_rw_w, rw_w_h, 16, cudaMemcpyHostToDevice), "rw_w h2d");

    // Stream state allocator helper (used for both training streams and single-stream validation).
    struct StreamBuf {
        int S, P, C, D, W;
        bool use_rw, bwd;
        float *ema=nullptr,*ema_g=nullptr,*rw_ema=nullptr,*rw_g=nullptr,*share=nullptr,*last_rw=nullptr;
        int32_t *last_use=nullptr,*clock_s=nullptr,*t_arr=nullptr;
        uint8_t *active=nullptr,*valid=nullptr;
        float *topic_avg=nullptr,*topic_shift=nullptr,*ctx=nullptr,*shared_in=nullptr;
        float *dirs=nullptr,*d_dirs=nullptr,*route_dirs=nullptr,*d_route_dirs=nullptr,*f1_h=nullptr,*fg=nullptr,*dfg=nullptr;
        float *tgt=nullptr,*z0=nullptr,*h0=nullptr,*h1=nullptr,*dlogits=nullptr;
        float *loss_s=nullptr,*loss_c=nullptr;
        void alloc(int s_, int p_, int c_, int d_, int w_, bool rw_, bool bwd_) {
            S=s_; P=p_; C=c_; D=d_; W=w_; use_rw=rw_; bwd=bwd_;
            auto mf = [](float*& ptr, size_t n){ ck(cudaMalloc(&ptr, n*4), "sb f"); ck(cudaMemset(ptr, 0, n*4), "sb z"); };
            auto mi = [](int32_t*& ptr, size_t n){ ck(cudaMalloc(&ptr, n*4), "sb i"); ck(cudaMemset(ptr, 0, n*4), "sb zi"); };
            auto mu = [](uint8_t*& ptr, size_t n){ ck(cudaMalloc(&ptr, n), "sb u"); ck(cudaMemset(ptr, 0, n), "sb zu"); };
            mf(ema, (size_t)S*P*kNEma);
            if (bwd) mf(ema_g, (size_t)S*P*kNEma);
            if (use_rw) { mf(rw_ema, (size_t)S*P*kNEma); if (bwd) mf(rw_g, (size_t)S*P*kNEma); mf(last_rw, (size_t)S*P); }
            mf(share, (size_t)S*P);
            mi(last_use, (size_t)S*P); mi(clock_s, (size_t)S); mi(t_arr, (size_t)S);
            mu(active, (size_t)S); mu(valid, (size_t)S*4);
            mf(topic_avg, (size_t)S*kNTopic*C); mf(topic_shift, (size_t)S*kNTopic);
            mf(ctx, (size_t)S*C); mf(shared_in, (size_t)S*(kNTopic+2));
            mf(dirs, (size_t)S*4*D); mf(f1_h, (size_t)S*W); mf(fg, (size_t)S*2*W);
            mf(route_dirs, (size_t)S*4*D);
            mf(tgt, (size_t)S*P*4); mf(loss_s, 4); mf(loss_c, 4);
            if (bwd) {
                mf(d_dirs, (size_t)S*4*D); mf(dfg, (size_t)S*2*W);
                mf(d_route_dirs, (size_t)S*4*D);
                mf(z0, (size_t)S*P*W); mf(h0, (size_t)S*P*W); mf(h1, (size_t)S*P*W);
                mf(dlogits, (size_t)S*P*4);
            }
        }
    };
    StreamBuf tr_sb, va_sb;
    tr_sb.alloc(S, P, C, D, W, use_rw, true);
    va_sb.alloc(1, P, C, D, W, use_rw, false);

    float* d_gnorm = nullptr;
    ck(cudaMalloc(&d_gnorm, 4), "gnorm");

    // Trace sampling probabilities.
    std::vector<double> probs(tr_tab.meta.size(), 1.0);
    if (!weights_str.empty()) {
        size_t pos = 0, idx = 0;
        while (pos < weights_str.size() && idx < probs.size()) {
            size_t cm = weights_str.find(',', pos);
            probs[idx++] = std::strtod(weights_str.substr(pos, cm - pos).c_str(), nullptr);
            if (cm == std::string::npos) break;
            pos = cm + 1;
        }
    } else {
        for (size_t i = 0; i < tr_tab.meta.size(); ++i)
            probs[i] = std::pow((double)std::max(1, tr_tab.meta[i].n - seg_len), 0.75);
    }
    std::discrete_distribution<size_t> tr_dist(probs.begin(), probs.end());

    std::vector<int32_t> starts(S, 0), next_t(S, 0), stops(S, 0), h_t(S, 0);
    std::vector<uint8_t> h_act(S, 0), h_mask(S, 0), h_use(S, 0);

    auto update_streams = [&](StreamBuf& sb, const GpuTable& tab, const std::vector<int32_t>& ts, const std::vector<uint8_t>& act) {
        ck(cudaMemcpy(sb.t_arr, ts.data(), sb.S * 4, cudaMemcpyHostToDevice), "ts");
        ck(cudaMemcpy(sb.active, act.data(), sb.S, cudaMemcpyHostToDevice), "act");
        k_decay_hist<<<(sb.S * P + 255) / 256, 256>>>(sb.S, P, sb.t_arr, sb.active, d_alpha,
            sb.ema, sb.ema_g, sb.rw_ema, sb.rw_g, sb.share, sb.last_rw, sb.clock_s);
        k_scatter_hist<<<sb.S, 256>>>(sb.S, P, tab.n_windows, sb.t_arr, sb.active,
            tab.ptr, tab.ids, tab.counts, tab.wsum, tab.rows, d_alpha,
            sb.ema, sb.ema_g, sb.rw_ema, sb.rw_g, sb.last_use, sb.share, sb.last_rw);
        k_standardize_and_topic<<<sb.S, 256>>>(sb.S, C, sb.t_arr, sb.active,
            tab.hidden, tab.has_h, d_topic_step, sb.ctx, sb.topic_avg, sb.topic_shift);
        if (use_route) {
            k_route_dirs_fwd<<<dim3(sb.S, kNRanges), 128>>>(sb.S, P, D, sb.ema, sb.share,
                prm.d, pR.d, sb.route_dirs);
        }
    };

    auto eval_val = [&]() -> std::pair<float, std::vector<float>> {
        k_alpha_from_theta<<<(L * kNEma + 63) / 64, 64>>>(pth.d, L, E, d_alpha);
        std::vector<uint8_t> m1(1, 1), a1(1, 1);
        ck(cudaMemcpy(va_sb.active, m1.data(), 1, cudaMemcpyHostToDevice), "vm");
        int rx = std::max(P * kNEma, kNTopic * C);
        k_reset_streams<<<dim3((rx + 255) / 256, 1), 256>>>(1, P, C, va_sb.active,
            va_sb.ema, nullptr, va_sb.rw_ema, nullptr, va_sb.last_use, va_sb.share, va_sb.last_rw,
            va_sb.clock_s, va_sb.topic_avg, va_sb.topic_shift);
        ck(cudaMemset(va_sb.loss_s, 0, 16), "vls");
        ck(cudaMemset(va_sb.loss_c, 0, 16), "vlc");
        int nw = val_host.n_windows();
        int vwarm = std::min(warm, nw / 5);
        for (int j = 0; j < nw - kHorizon - 1; ++j) {
            std::vector<int32_t> tj(1, j);
            update_streams(va_sb, va_tab, tj, a1);
            if (j >= vwarm && (j - vwarm) % val_step == 0) {
                ck(cudaMemset(va_sb.tgt, 0, (size_t)P * 4 * 4), "vtgt");
                k_build_targets<<<1, 256>>>(1, P, va_tab.n_windows, va_sb.t_arr, va_tab.end, va_sb.active,
                    va_tab.ptr, va_tab.ids, va_sb.tgt, va_sb.valid);
                k_make_ctx_shared<<<1, 256>>>(1, C, va_sb.t_arr, va_tab.hidden, va_tab.has_h,
                    va_sb.topic_shift, va_tab.new_req, va_tab.req_start, va_sb.ctx, va_sb.shared_in);
                k_dirs_fwd<<<dim3(1, 4), D>>>(1, C, D, va_sb.ctx, pU.d, va_sb.dirs);
                k_film_fwd<<<1, 128>>>(1, C, W, va_sb.ctx, pf1w.d, pf1b.d, pf2w.d, pf2b.d, va_sb.f1_h, va_sb.fg);
                k_pair_fwd<<<(P + 255) / 256, 256>>>(1, P, E, D, W, mlp_in, use_rw ? 1 : 0,
                    va_sb.ema, va_sb.rw_ema, va_sb.last_use, va_sb.share, va_sb.last_rw, va_sb.clock_s,
                    va_tab.rank_log, va_sb.shared_in, va_sb.dirs, va_sb.route_dirs, use_route ? 1 : 0,
                    pE.d, pb.d, va_sb.fg,
                    pM0.d, pmb0.d, pM2.d, pmb2.d, pM4.d, pmb4.d, va_sb.tgt, va_sb.valid,
                    d_rw_w, 1.0f, nullptr, nullptr, nullptr, nullptr, va_sb.loss_s, va_sb.loss_c, nullptr, 0);
            }
        }
        float ls[4], lc[4];
        ck(cudaMemcpy(ls, va_sb.loss_s, 16, cudaMemcpyDeviceToHost), "vls d2h");
        ck(cudaMemcpy(lc, va_sb.loss_c, 16, cudaMemcpyDeviceToHost), "vlc d2h");
        std::vector<float> pr(4);
        double num = 0.0, den = 0.0;
        for (int r = 0; r < 4; ++r) {
            pr[r] = ls[r] / std::max(lc[r], 1.0f);
            if (lc[r] > 0) { num += rw_w_h[r] * pr[r]; den += rw_w_h[r]; }
        }
        return {(float)(num / std::max(den, 1e-12)), pr};
    };

    float best_val = 1e9f;
    std::vector<float> best_r(4, 0.0f);
    int warmup_steps = std::min(400, steps / 10);
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < steps; ++step) {
        k_alpha_from_theta<<<(L * kNEma + 63) / 64, 64>>>(pth.d, L, E, d_alpha);

        // Refill completed streams.
        bool any_end = false;
        for (int s = 0; s < S; ++s) {
            if (next_t[s] >= stops[s]) {
                h_mask[s] = 1; any_end = true;
                const auto& m = tr_tab.meta[tr_dist(rng)];
                int seg = std::min(seg_len, m.n - kHorizon - 2);
                std::uniform_int_distribution<int> lo_d(0, std::max(0, m.n - seg - kHorizon - 1));
                starts[s] = m.off + lo_d(rng);
                stops[s] = starts[s] + seg;
            } else {
                h_mask[s] = 0;
            }
        }
        if (any_end) {
            ck(cudaMemcpy(tr_sb.active, h_mask.data(), S, cudaMemcpyHostToDevice), "rm");
            int rx = std::max(P * kNEma, kNTopic * C);
            k_reset_streams<<<dim3((rx + 255) / 256, S), 256>>>(S, P, C, tr_sb.active,
                tr_sb.ema, tr_sb.ema_g, tr_sb.rw_ema, tr_sb.rw_g, tr_sb.last_use, tr_sb.share, tr_sb.last_rw,
                tr_sb.clock_s, tr_sb.topic_avg, tr_sb.topic_shift);
            for (int j = 0; j < warm; ++j) {
                for (int s = 0; s < S; ++s) h_t[s] = starts[s] + j;
                update_streams(tr_sb, tr_tab, h_t, h_mask);
            }
            for (int s = 0; s < S; ++s) if (h_mask[s]) next_t[s] = starts[s] + warm;
        }

        for (int j = 0; j < decide_every; ++j) {
            for (int s = 0; s < S; ++s) { h_t[s] = next_t[s] + j; h_act[s] = (h_t[s] < stops[s]) ? 1 : 0; }
            update_streams(tr_sb, tr_tab, h_t, h_act);
        }
        int n_usable = 0;
        for (int s = 0; s < S; ++s) {
            int nxt = std::min(next_t[s] + decide_every, stops[s]);
            h_use[s] = (nxt > next_t[s] && nxt - starts[s] > warm) ? 1 : 0;
            if (h_use[s]) n_usable++;
            next_t[s] = nxt;
            h_t[s] = nxt - 1;
        }
        if (n_usable == 0) continue;

        float wsum_tot = 0.0f;
        for (int r = 0; r < 4; ++r) wsum_tot += rw_w_h[r];
        float inv_denom = 1.0f / std::max(1.0f, (float)n_usable * (float)P * wsum_tot);

        for (Param* p : all_params) ck(cudaMemset(p->g, 0, p->count * 4), "zg");
        ck(cudaMemset(tr_sb.tgt, 0, (size_t)S * P * 4 * 4), "ztgt");
        ck(cudaMemset(tr_sb.loss_s, 0, 16), "zls");
        ck(cudaMemset(tr_sb.loss_c, 0, 16), "zlc");
        ck(cudaMemset(tr_sb.d_dirs, 0, (size_t)S * 4 * D * 4), "zdd");
        if (use_route) ck(cudaMemset(tr_sb.d_route_dirs, 0, (size_t)S * 4 * D * 4), "zddr");
        ck(cudaMemset(tr_sb.dfg, 0, (size_t)S * 2 * W * 4), "zdfg");
        ck(cudaMemcpy(tr_sb.t_arr, h_t.data(), S * 4, cudaMemcpyHostToDevice), "t_cur");
        ck(cudaMemcpy(tr_sb.active, h_use.data(), S, cudaMemcpyHostToDevice), "use");

        k_build_targets<<<S, 256>>>(S, P, tr_tab.n_windows, tr_sb.t_arr, tr_tab.end, tr_sb.active,
            tr_tab.ptr, tr_tab.ids, tr_sb.tgt, tr_sb.valid);
        k_make_ctx_shared<<<S, 256>>>(S, C, tr_sb.t_arr, tr_tab.hidden, tr_tab.has_h,
            tr_sb.topic_shift, tr_tab.new_req, tr_tab.req_start, tr_sb.ctx, tr_sb.shared_in);
        k_dirs_fwd<<<dim3(S, 4), D>>>(S, C, D, tr_sb.ctx, pU.d, tr_sb.dirs);
        k_film_fwd<<<S, 128>>>(S, C, W, tr_sb.ctx, pf1w.d, pf1b.d, pf2w.d, pf2b.d, tr_sb.f1_h, tr_sb.fg);
        k_pair_fwd<<<(S * P + 255) / 256, 256>>>(S, P, E, D, W, mlp_in, use_rw ? 1 : 0,
            tr_sb.ema, tr_sb.rw_ema, tr_sb.last_use, tr_sb.share, tr_sb.last_rw, tr_sb.clock_s,
            tr_tab.rank_log, tr_sb.shared_in, tr_sb.dirs, tr_sb.route_dirs, use_route ? 1 : 0,
            pE.d, pb.d, tr_sb.fg,
            pM0.d, pmb0.d, pM2.d, pmb2.d, pM4.d, pmb4.d, tr_sb.tgt, tr_sb.valid,
            d_rw_w, inv_denom, tr_sb.z0, tr_sb.h0, tr_sb.h1, tr_sb.dlogits,
            tr_sb.loss_s, tr_sb.loss_c, tr_sb.d_dirs, 1);
        k_pair_bwd<<<(S * P + 255) / 256, 256>>>(S, P, E, D, W, mlp_in, use_rw ? 1 : 0,
            tr_sb.ema, tr_sb.ema_g, tr_sb.rw_ema, tr_sb.rw_g, tr_sb.last_use, tr_sb.share,
            tr_sb.last_rw, tr_sb.clock_s, tr_tab.rank_log, tr_sb.shared_in, tr_sb.dirs,
            tr_sb.route_dirs, pR.d, prm.d, use_route ? 1 : 0,
            pE.d, tr_sb.fg, pM0.d, pM2.d, pM4.d, tr_sb.z0, tr_sb.h0, tr_sb.h1, tr_sb.dlogits,
            pth.d, pE.g, pb.g, pM0.g, pmb0.g, pM2.g, pmb2.g, pM4.g, pmb4.g, tr_sb.dfg,
            tr_sb.d_dirs, tr_sb.d_route_dirs, pth.g);
        k_dirs_bwd_U<<<dim3((C * D + 255) / 256, 4), 256>>>(S, C, D, tr_sb.ctx, tr_sb.d_dirs, pU.g);
        if (use_route) {
            k_route_dirs_bwd_R<<<((P * D + 255) / 256), 256>>>(S, P, D, tr_sb.ema, tr_sb.share,
                prm.d, tr_sb.d_route_dirs, pR.g);
            k_route_dirs_bwd_mix<<<dim3(S, kNRanges), 256>>>(S, P, D, tr_sb.ema, tr_sb.share,
                pR.d, tr_sb.d_route_dirs, prm.g);
        }
        k_film_bwd<<<(std::max(2 * W, W) + 127) / 128, 128>>>(S, C, W, tr_sb.ctx, tr_sb.f1_h, pf2w.d,
            tr_sb.dfg, pf1w.g, pf1b.g, pf2w.g, pf2b.g);

        ck(cudaMemset(d_gnorm, 0, 4), "zgn");
        for (Param* p : all_params) k_sum_sq<<<((int)p->count + 255) / 256, 256>>>((int)p->count, p->g, d_gnorm);
        float gn2 = 0.0f;
        ck(cudaMemcpy(&gn2, d_gnorm, 4, cudaMemcpyDeviceToHost), "gn d2h");
        float gn = std::sqrt(gn2);
        float gscale = (gn > 2.0f) ? (2.0f / gn) : 1.0f;

        float lr_cur;
        if (step < warmup_steps) lr_cur = lr * (float)(step + 1) / (float)std::max(1, warmup_steps);
        else {
            float x = std::min(1.0f, (float)(step - warmup_steps) / (float)std::max(1, steps - warmup_steps));
            lr_cur = 2e-5f + 0.5f * (lr - 2e-5f) * (1.0f + std::cos(3.14159265f * x));
        }
        float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1.0f - std::pow(b1, (float)(step + 1));
        float bc2 = 1.0f - std::pow(b2, (float)(step + 1));
        for (Param* p : all_params)
            k_adamw<<<((int)p->count + 255) / 256, 256>>>((int)p->count, p->d, p->g, p->m, p->v,
                lr_cur, p->wd, b1, b2, bc1, bc2, gscale);

        if ((step + 1) % eval_every == 0 || step + 1 == steps) {
            float ls[4], lc[4];
            ck(cudaMemcpy(ls, tr_sb.loss_s, 16, cudaMemcpyDeviceToHost), "ls");
            ck(cudaMemcpy(lc, tr_sb.loss_c, 16, cudaMemcpyDeviceToHost), "lc");
            double tnum = 0, tden = 0;
            for (int r = 0; r < 4; ++r) if (lc[r] > 0) { tnum += rw_w_h[r] * (ls[r] / lc[r]); tden += rw_w_h[r]; }
            auto [vl, pr] = eval_val();
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5d: tr=%.5f val=%.5f R=[%.4f,%.4f,%.4f,%.4f] gn=%.2f (%.1fs)\n",
                        step + 1, tnum / std::max(tden, 1e-12), vl, pr[0], pr[1], pr[2], pr[3], gn, el);
            std::fflush(stdout);
            if (vl < best_val) {
                best_val = vl;
                best_r = pr;
                write_xxqf1(out_path, L, E, C, D, W, use_rw, use_route, all_params, rank_log);
            }
        }
    }
    std::printf("best val=%.5f R=[%.5f,%.5f,%.5f,%.5f] -> %s\n",
                best_val, best_r[0], best_r[1], best_r[2], best_r[3], out_path.c_str());
    tr_tab.free_all(); va_tab.free_all();
    return 0;
}
