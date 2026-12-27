"""Curated, strictly disjoint prompt banks for Qwen4 expert-forecast training/eval.

Split:
  - TRAIN_PROMPTS: 96 prompts (8 domains x 12), collected in 4 balanced rounds of 24 prompts.
  - VAL_PROMPTS:   16 unseen prompts (8 domains x 2), used for checkpoint selection & plateau detection.
  - TEST_PROMPTS:   8 triple-blind prompts (8 domains x 1), never used for training or checkpoint selection.
"""

TRAIN_PROMPTS = {
    "cpp_cuda": [
        "Implement a thread-safe bounded ring buffer in C++20 with lock-free SPSC fast path, acquire/release atomics, and unit test edge cases.",
        "Write a CUDA kernel in standard CUDA C++ for row-wise RMSNorm over fp16 inputs with warp shuffle reductions and vectorized float4 loads.",
        "Design a slab allocator in C++20 with thread-local freelists, intrusive metadata, hugepage backing, and leak detection in debug builds.",
        "Implement a parallel radix sort skeleton in CUDA C++ using warp-level ballot prefix sums and shared-memory scatter staging.",
        "Write a C++20 RAII wrapper around Linux io_uring submission and completion queues supporting batched pread calls and clean cancellation.",
        "Design a false-sharing-free per-core histogram aggregator in C++20 using cache-line alignment and relaxed atomics with epoch snapshots.",
        "Implement a vectorized AVX2 fp16-to-fp32 dot product routine with tail handling, alignment notes, and throughput calculations.",
        "Write a CUDA kernel fusing bias-add, SiLU gating, and elementwise multiply with half2 vectorized loads and explicit boundary guards.",
        "Build a zero-allocation C++20 JSON streaming parser using std::string_view that handles escapes, UTF-8 surrogates, and nested limits.",
        "Design a double-buffered pinned host-to-device CUDA transfer pipeline overlapping cudaMemcpyAsync with kernel execution on two streams.",
        "Write a C++20 intrusive doubly linked list and fixed-capacity W-TinyLFU cache supporting O(1) lookup, touch, and eviction.",
        "Explain how to optimize CUDA register pressure and shared-memory bank conflicts for a 32x32 matrix transpose kernel, with complete code.",
    ],
    "python_backend": [
        "Design a Python CLI using argparse and sqlite3 that indexes a git repository's commit stats and detects hot-spot files over the last 90 days.",
        "Refactor a monolithic Python HTTP handler into testable service and repository classes, then write pytest unit tests covering error branches.",
        "Write a Python async task scheduler supporting per-host rate limits, exponential backoff with jitter, graceful cancellation, and bounded concurrency.",
        "Implement a streaming NDJSON HTTP client in Python asyncio with reconnect backoff, idle timeouts, and backpressure-safe queues.",
        "Design a Python LRU+TTL disk-backed HTTP cache with atomic temp-file writes, SHA-256 keys, and size-bounded background eviction.",
        "Write a FastAPI service sketch with strict Pydantic validation, structured JSON error responses, request IDs, and graceful shutdown hooks.",
        "Build a Python tokenizer pre-splitter benchmark comparing regex engines, memory usage, and throughput across ASCII, CJK, and code inputs.",
        "Implement a deterministic retry decorator in Python supporting idempotency keys, circuit-breaker state transitions, and jitter strategies.",
        "Write a pure-stdlib Python reverse proxy forwarding SSE streams while sanitizing hop-by-hop headers and handling client disconnects.",
        "Design a SQLite write-ahead log compaction and backup tool in Python using the online backup API and integrity verification.",
        "Implement a Python dependency-graph topological sorter with cycle path reporting and parallel wave scheduling using ThreadPoolExecutor.",
        "Write a compact binary framing protocol encoder/decoder in Python using struct and memoryview with fuzz-style roundtrip tests.",
    ],
    "polyglot_code": [
        "Implement a minimal recursive-descent JSON parser in Rust with zero external crates, returning clear line/column syntax errors.",
        "Write a PostgreSQL schema and window-function query to compute rolling 7-day active user retention and churn cohorts efficiently with indexes.",
        "Write a POSIX shell script that safely rotates compressed log files, verifies checksums, skips open files, and supports --dry-run.",
        "Implement a bounded worker pool in Go using context cancellation, buffered channels, panic recovery, and graceful drain on SIGTERM.",
        "Write a TypeScript streaming SSE client class with AbortController support, partial-chunk buffering, and typed event callbacks.",
        "Implement a copy-on-write persistent B-tree node update in Rust explaining lifetime/Arc ownership tradeoffs and cloning cost.",
        "Write a SQL query using recursive CTEs to detect cycles in a directed dependency graph and compute shortest path depths.",
        "Implement a virtual scroll list component algorithm in TypeScript computing visible windows, overscan rows, and dynamic height estimates.",
        "Write a Go gRPC health-check interceptor that tracks sliding-window error rates and sheds load gracefully under memory pressure.",
        "Implement a compact lexer for a C-like expression language in Zig or C99 with span tracking and zero heap allocations per token.",
        "Write an AWK/POSIX pipeline to parse nginx access logs, compute p50/p95/p99 latency per route, and flag 5xx spikes.",
        "Design a React state reducer for a multi-tab streaming chat UI handling token deltas, abort races, retries, and optimistic messages.",
    ],
    "debugging_agentic": [
        "Debug a subtle use-after-free in an async io_uring buffer pool when requests complete out of order during shutdown, and show the fixed ownership model.",
        "Review this hypothetical patch plan: removing an mmap disk fallback in an inference server. List concrete failure modes, logging changes, API error codes, and verification tests.",
        "Create a step-by-step debugging checklist for a CUDA illegal memory access error that only reproduces after 200K tokens of context in a long-running server.",
        "Outline a safe incremental refactoring plan to split a 7,000-line C++ engine file into focused compilation units without breaking ABI or build times.",
        "Write structured code-review comments covering concurrency bugs, integer overflow, error handling, and API ergonomics for an LRU cache implementation.",
        "Design a diagnostic protocol to separate PCIe bandwidth limits, CPU page-cache thrashing, and GPU kernel latency during Mixture-of-Experts decode.",
        "Given a mysterious 2x regression in steady-state throughput after a kernel edit, outline a minimal bisection and Nsight Compute verification workflow.",
        "List concrete root causes and fixes when an OpenAI-compatible SSE server occasionally drops the final usage chunk or emits duplicate tool-call deltas.",
        "Review a proposed change that replaces per-request mutex locking with lock-free atomics in a token counter and pointer ring; identify subtle ordering bugs.",
        "Build a triage decision tree for Linux OOM-killer events caused by pinned CUDA host memory vs anonymous KV mmap vs page-cache growth.",
        "Write a tool-calling JSON schema and agent execution loop with sandboxing, timeout enforcement, truncated-output recovery, and retry limits.",
        "Diagnose why a greedy speculative decoder matches CPU parity on short prompts yet diverges at token 120 on 200K context; design targeted isolation tests.",
    ],
    "tech_prose": [
        "Write a concise technical postmortem for a production cache stampede outage caused by synchronized TTL expiry, including timeline, root cause, and fixes.",
        "Compare B-trees, LSM-trees, and learned indexes for write-heavy time-series telemetry on NVMe SSDs, focusing on tail latency and write amplification.",
        "Draft an onboarding guide for a systems engineer joining a GPU inference engine team, covering profiling, numerical parity checks, and debugging hangs.",
        "Write a clear executive summary proposing a phased migration from a legacy batch ETL pipeline to incremental streaming ingestion with rollback criteria.",
        "Write a field guide for running reproducible performance benchmarks on laptops, covering thermal throttling, CPU frequency scaling, and page cache noise.",
        "Write an RFC arguing for strict memory-budget admission control and explicit error responses over silent swap/disk fallback in a local LLM engine.",
        "Compare epoll, kqueue, io_uring, and thread-per-connection architectures for high-concurrency low-payload TCP services.",
        "Draft a release-notes style engineering summary explaining how sparse attention caching, quantized KV, and MTP verification interact in practice.",
        "Write a design doc contrasting two-tier VRAM+RAM zero-copy inference against three-tier NVMe-backed offloading on consumer 6 GB GPUs.",
        "Compare Protobuf, FlatBuffers, Cap'n Proto, and raw length-prefixed binary formats for IPC between a Python HTTP frontend and a C++ daemon.",
        "Explain practical trade-offs between monolithic repositories and polyrepos for a small systems team shipping C++, CUDA, and Python tooling.",
        "Write a concise architecture overview of copy-on-write filesystems (ZFS, Btrfs, APFS) covering checksums, snapshots, and random-write fragmentation.",
    ],
    "general_prose": [
        "Write an essay examining how memory bandwidth walls reshaped processor architecture from single-core scaling through chiplets and HBM.",
        "Explain how modern garbage collectors balance throughput, pause time, and memory overhead, contrasting tracing generational GC with reference counting.",
        "Explain the history and practical trade-offs of lossless compression algorithms from Huffman and LZ77 to Zstandard and ANS.",
        "Write an accessible explanation of how GPS satellites maintain nanosecond accuracy using atomic clocks and relativistic time corrections.",
        "Describe how submarine fiber-optic cables carry global internet traffic, including optical amplifiers, landing stations, and fault repair ships.",
        "Explain how error-correcting codes like Reed-Solomon and LDPC allow scratched discs, noisy radios, and flash SSDs to recover exact bits.",
        "Write a crisp essay on why simple predictable data structures often beat theoretically optimal pointer-heavy structures on modern CPUs.",
        "Explain how electric grid frequency regulation balances supply and demand second by second across spinning turbines and battery storage.",
        "Describe the evolution of computer storage media from magnetic core and floppy disks through HDDs, SLC/TLC/QLC NAND, and 3D XPoint.",
        "Explain how weather forecasting evolved from Richardson's hand calculations to ensemble numerical weather prediction and ML surrogates.",
        "Write a clear guide explaining floating-point arithmetic pitfalls (rounding, cancellation, subnormals, associativity) using concrete examples.",
        "Explain how DNS resolution, recursive caches, TTLs, Anycast BGP, and TLS handshakes collaborate during the first 100 ms of loading a web page.",
    ],
    "stem_math": [
        "Derive the roofline bound for grouped matrix-vector multiplication on a 6 GB laptop GPU with 192 GB/s memory bandwidth and 15 TFLOPS FP32 compute, then compute arithmetic intensity.",
        "Prove that Dijkstra's algorithm fails with negative edge weights, show the minimal counterexample, and derive the time complexity of Bellman-Ford with early exit.",
        "Solve the damped harmonic oscillator differential equation across underdamped, critically damped, and overdamped regimes with physical interpretations.",
        "Explain Raft consensus leader election and log safety invariants, proving why a committed entry from a previous term cannot be overwritten by a new leader.",
        "Use Bayes' theorem to analyze a multi-stage medical screening protocol with base rate 0.2%, sensitivity 98%, and specificity 95%, including false positive rate after two tests.",
        "Derive the Shannon-Hartley channel capacity theorem intuition from sphere packing in high-dimensional Gaussian noise, and compute bits/s/Hz at 20 dB SNR.",
        "Analyze Linux virtual memory page fault handling, TLB shootdowns across cores, hugepages tradeoffs, and copy-on-write fork overhead.",
        "Show how singular value decomposition gives the optimal rank-k Frobenius approximation (Eckart-Young-Mirsky theorem) and connect it to LoRA fine-tuning.",
        "Derive the closed-form solution and convergence rate of gradient descent with Polyak momentum vs Nesterov acceleration on quadratic bowls.",
        "Explain Bloom filters and Cuckoo filters mathematically: derive the optimal hash count k and false-positive rate as a function of bits per element.",
        "Derive the time and memory complexity of standard self-attention versus grouped-query attention and sliding-window sparse attention at 512K context.",
        "Solve the birthday paradox approximation using Taylor expansion, calculate collision probabilities for 32-bit, 64-bit, and 128-bit hashes, and discuss truncation risks.",
    ],
    "structured_ops": [
        "Produce a valid JSON OpenAPI 3.1 schema snippet for a streaming chat-completions endpoint supporting tool calls, usage stats, and structured error payloads.",
        "Extract a normalized JSON task graph with dependencies, risks, and validation commands for automating a Linux x86_64 release tarball build and SHA-256 verification.",
        "Write a concise migration guide with before/after config snippets for switching an inference client from legacy completions to responses API with reasoning budgets.",
        "Write a hardened systemd unit file and drop-in config for a local GPU inference daemon with restart policies, memory limits, sandboxing, and log rotation.",
        "Draft a GitHub Actions CI/CD YAML workflow building a C++/CUDA project with caching, artifact checksums, static checks, and tagged release publishing.",
        "Write a structured JSON benchmark report schema capturing hardware specs, commit SHA, cold vs warm cache metrics, percentiles, and validity flags.",
        "Create a Linux kernel sysctl tuning profile (with explanations and rollback commands) for low-latency NVMe random reads and bounded page-cache reclaim.",
        "Output a structured threat model in YAML for exposing a local LLM HTTP API on a LAN, listing mitigations for SSRF, path traversal, prompt injection, and DoS.",
        "Write a Dockerfile multi-stage build (and security notes) for a minimal Python+C++ runtime container with non-root user and pinned base digests.",
        "Produce a structured JSON changelog generator spec and commit-prefix policy mapping conventional commits to SemVer bumps and release sections.",
        "Write a Prometheus alert rules YAML file monitoring GPU VRAM headroom, RAM available floor, decode p95 latency, error rate, and disk read spikes.",
        "Generate a clean database migration plan (up SQL, down SQL, backfill script outline, lock-safety notes) for adding partitioned time-series metrics tables.",
    ],
}

VAL_PROMPTS = {
    "cpp_cuda": [
        "Write a lock-free MPSC queue in C++20 with ABA safety, cache-line padding, and a clear proof of memory-ordering visibility.",
        "Implement a tiled warp-level reduction + softmax CUDA kernel in standard CUDA C++ handling arbitrary row lengths cleanly.",
    ],
    "python_backend": [
        "Design a Python async rate-limited web crawler skeleton with robots.txt caching, connection pooling, deduplication, and clean shutdown.",
        "Implement a zero-dependency Python configuration loader supporting TOML-like sections, env interpolation, schema checks, and source-line errors.",
    ],
    "polyglot_code": [
        "Implement a minimal LRU cache with O(1) operations in Go using container/list and maps, then contrast with an intrusive array-backed version in Rust.",
        "Write a TypeScript typed RPC bridge over WebSockets with request correlation IDs, timeouts, reconnects, and cancellation.",
    ],
    "debugging_agentic": [
        "Output a structured JSON incident-response playbook for GPU out-of-memory spikes under concurrent streaming requests, with triage queries and mitigation steps.",
        "Write a rigorous verification plan for testing bit-exact parity between CPU reference code and fused quantized CUDA kernels across edge shapes.",
    ],
    "tech_prose": [
        "Write a balanced engineering memo comparing synchronous IPC, Unix domain sockets, and shared-memory ring buffers for local LLM daemon protocols.",
        "Write a concise comparison of write-through, write-back, and bypassing cache policies for tiered GPU-RAM-NVMe model serving.",
    ],
    "general_prose": [
        "Explain how compilers lower high-level closures and async/await state machines into flat stack frames, illustrating with a concrete timeline.",
        "Write a clear explanation of how public-key cryptography and digital signatures establish trust without a shared secret before communication.",
    ],
    "stem_math": [
        "Derive the variance reduction achieved by antithetic variates and control variates in Monte Carlo integration, with a worked example for exp(x) on [0, 1].",
        "Analyze flash attention tiling on SRAM: derive the exact HBM read/write byte count as a function of sequence length, head dim, and tile size.",
    ],
    "structured_ops": [
        "Produce a JSON schema and sample payload describing multi-tier cache telemetry (VRAM/RAM/disk hit counts, eviction latency, and admission rate).",
        "Write a PostgreSQL backup/restore verification runbook in structured markdown + shell commands covering pg_basebackup, WAL replay, and PITR drills.",
    ],
}

TEST_PROMPTS = {
    "cpp_cuda": [
        "Write a lock-free concurrent hash table design in C++20 using epoch-based reclamation, explaining memory ordering for lookups and resizes.",
    ],
    "python_backend": [
        "Implement a lightweight Python metrics collector aggregating streaming histograms (HDR-like buckets) and exporting Prometheus text format.",
    ],
    "polyglot_code": [
        "Implement a compact streaming UTF-8 validator and rune decoder in Rust with branchless ASCII fast-path and malformed-sequence tests.",
    ],
    "debugging_agentic": [
        "Draft a JSON deployment checklist for rolling out a quantized GPU inference service with canary health probes, rollback triggers, and SLOs.",
    ],
    "tech_prose": [
        "Write a concise technical essay on how NVMe queues, DMA rings, and io_uring reshape Linux storage latency for random read workloads.",
    ],
    "general_prose": [
        "Explain how acoustic noise-cancelling headphones combine feedforward/feedback microphones, adaptive filters, and phase inversion in real time.",
    ],
    "stem_math": [
        "Derive the backpropagation equations for RMSNorm and SwiGLU layers, and verify numerical stability when variance approaches zero.",
    ],
    "structured_ops": [
        "Write a systemd-nspawn or bubblewrap isolation profile in YAML + shell flags explaining bind mounts, namespaces, and tmpfs limits.",
    ],
}
