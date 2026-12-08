# Serving architecture

Scope: audit section 8. Read from source, 2026-12-08.

## 1. What the repository has today

| Concern | State | Evidence |
|---|---|---|
| HTTP server | **None** | No `hyper`/`axum`/`actix`/`warp` server anywhere in `crates/`; no `TcpListener` serving requests |
| OpenAI-compatible REST API | **None** | - |
| `/v1/models`, `/v1/chat/completions`, `/v1/completions` | **None** | - |
| SSE streaming | **None** | - |
| Streaming callback (library-level) | Planned in W1 | `docs/V3.md:120-122` |
| Batch queue | **Yes, grouping only** | `crates/rci-runtime/src/batching.rs:71` (`BatchQueue<T>`) |
| Fused multi-sequence execution | **No** | `docs/V3.md` W5 gap: executes one sequence at a time |
| Cancellation | **Yes, library-level** | `crates/rci-runtime/src/cancellation.rs` |
| Concurrency | Bounded scoped compute contexts | `crates/rci-scheduler/src/lib.rs:14-90` (`ComputeConfig`, `ComputeContext`) |
| Auth / API keys | **None** | - |
| Metrics / health | **None** in the library | `rci-bench` is a benchmark harness, not a service |
| Model load/unload | Static per process | No registry of live instances |

So: the library has the *ingredients* (batching queue, cancellation, bounded
concurrency, KV cache) and no transport at all. That matches the plan's
"SDK-only" stance.

## 2. Is serving core or a separate service?

**Recommendation: a separate service crate that depends on the runtime, not
inside the core runtime.** Reasons, from the code:

1. The core crates are deliberately transport-free. Adding HTTP to
   `rci-runtime` would pull async networking into a workspace whose current
   dependencies are compute-only (`Cargo.toml`), worsening build time and the
   audit surface for users who only want inference.
2. `BatchQueue` (`batching.rs:71`) and cancellation already exist as library
   abstractions - exactly the seam a service should sit on.
3. ADR-005 currently says no serving product (`docs/V3.md` non-goals). Keeping it
   a separate crate makes that ADR reversible without touching the SDK.

**This is an owner decision** - `docs/V3.md` "Decisions needed" item 3 asks
whether to reopen ADR-005. My evidence supports "separate crate if reopened".

## 3. Recommended architecture

```
+-------------------------------------------------------------+
| embedding application / operator                            |
+------------------------------+------------------------------+
                               | HTTPS + SSE
+------------------------------v------------------------------+
| rci-serve (new, optional crate)                              |
|  - router: /v1/models, /v1/chat/completions, /v1/completions |
|  - auth (API key), rate limit, backpressure (bounded queue)  |
|  - request cancellation -> CancellationToken                |
|  - metrics (/metrics), health (/healthz, /readyz)            |
|  - model registry: load/unload, refcounted sessions          |
+------------------------------+------------------------------+
                               | library API (no HTTP)
+------------------------------v------------------------------+
| rci-runtime                                                 |
|  - Session / decoder / KV cache                             |
|  - BatchQueue -> (V3 W5) fused multi-sequence decode         |
|  - cancellation checks                                      |
+------------------------------+------------------------------+
                               |
+------------------------------v------------------------------+
| rci-model / rci-gguf / rci-quant / rci-kernels / rci-hardware|
+-------------------------------------------------------------+
```

## 4. Prioritised requirements

| Priority | Item | Why |
|---|---|---|
| P0 | `/v1/chat/completions` + `/v1/completions` JSON | the compatibility surface users expect |
| P0 | SSE streaming | without it, generation has no incremental output over HTTP |
| P0 | Request cancellation wired to `cancellation.rs` | already exists in the library; not using it would be a regression |
| P0 | Bounded admission / backpressure | `BatchQueue` alone does not limit memory; KV cache is per sequence |
| P0 | Error handling with stable HTTP codes | must distinguish bad request, unsupported model, OOM, cancelled |
| P1 | `/v1/models` | needed by most clients |
| P1 | API keys | even loopback deployments get exposed through tunnels |
| P1 | Health/readiness | load/unload makes readiness non-trivial |
| P1 | Metrics | required by this project's own evidence standard for perf claims |
| P2 | Multiple model instances | memory is the constraint; refcounted sessions first |
| P2 | Concurrency tuning | depends on W5 fused execution landing |

## 5. Preconditions before serving is worth building

Two V3 workstreams gate real value:

1. **W1 sampling** - without it a server can only return greedy output.
2. **W5 fused batching** - without it a server has a queue but no throughput
   scaling, so concurrency would only add latency.

Building the HTTP layer first would produce a service that cannot sample and
cannot batch - the "plan without tools" failure mode. **Sequence serving after
W1 and at least the batched decode of W5.**

## 6. Integration cost

| Option | Cost | Assessment |
|---|---|---|
| New `rci-serve` crate in workspace | Moderate: HTTP + SSE + auth + tests | **Recommended** |
| Embed server in `rci-runtime` | High: pollutes the SDK, breaks the transport-free design | Rejected |
| External server (llama.cpp / vLLM) | Low code, but abandons this project's runtime and its qualification | Out of scope |

## 7. What is UNVERIFIED

No client compatibility was tested (no server exists), no throughput or latency
numbers exist for concurrent requests, and whether the KV cache can be shared
safely across requests depends on W5's ownership design, which is unimplemented.
Any performance claim for serving would be fabricated at this stage.
