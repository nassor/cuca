# Changelog

## 0.11.2 - 2026-12-20

### Changed

- Dependencies raised to their latest releases: `rmcp` 3.16 (`plugin-mcp`), `wasmtime` 51.0.2
  (`plugin-sandbox`), and in the lock file `jsonschema` 0.66.1, `tracing` 0.1.45 and
  `tracing-subscriber` 0.3.24. `tokenizers` stays on 0.23, the version `candle-core` 0.11.1 (the
  latest) compiles, and `llvm-sys` stays pinned to 231.0.5 until a stable `cubecl-llvm` moves past
  `pliron-llvm` 0.19.

### Fixed

- `provider-local-cuda` and `provider-local-rocm` build from crates.io again: the `llvm-sys` pin
  listed under 0.11.1 is in this crate. The 0.11.1 crate on crates.io was published before the pin
  was added, so a fresh CUDA or ROCm build of it fails; use 0.11.2.

## 0.11.1 - 2026-12-20

### Added

- `service-evals`: an explicit-call service for evaluating LLM applications, both an application
  built on cuca and one built in any language that can write JSON Lines. It reads traces (built by
  hand, from one client call, from a `plugin-session-log` recording, from a JSONL file, or by
  running cases live against a model or your own agent loop), runs built-in and custom checks,
  and runs LLM judges (rubric, pairwise with a position-swap test, groundedness), each validated
  against human labels: true-positive and true-negative rates and a corrected pass rate with a
  bootstrap interval. It reports Wilson intervals, McNemar's test for comparing two runs, Cohen's
  kappa between labellers, retrieval metrics (hit rate, recall, precision, MRR, nDCG) and
  pass-rate gates, and writes a label sheet for people to fill in. Every bound refuses rather than
  truncates. The feature depends on `plugin-session-log`.
- `cuca eval --config evals.kdl` (with `--features server,service-evals`): runs an eval file and
  prints the JSON report. Exit status 0 when every gate passes, 1 when a gate fails, 2 when the eval
  could not run (a bad file, a provider not compiled in, every model call failing). Template:
  `examples/configs/evals.kdl`; example: `examples/evals.rs`.
- Documentation: a top-level Evaluations section (13 pages, from finding failure modes to gating
  a release in CI) and the `service-evals` reference page.

### Fixed

- `provider-local-cuda` and `provider-local-rocm` build again: `llvm-sys` is pinned to 231.0.5,
  because 231.0.6 stopped declaring the target-initialisation functions that `pliron-llvm` 0.19
  imports when CubeCL's LLVM bindings turn them off, so a fresh build failed to compile.
- Documentation: links in the summary box at the top of 11 pages (`href="@/..."`, which Zola does
  not resolve inside HTML) are now relative links.

## 0.11.0 - 2026-12-13

### Changed

- **Breaking:** `provider-local` is now a minimal core: it opens a GGUF file (a path, or a Hugging Face file already in the cache) and runs it on the CPU with plain decoding, continuous batching, the prefix cache and tiered experts, for 17 of the 21 architectures as main models (DeepSeek-V4.1 and Qwen4 need their features, the drafter architectures `gemma4-assistant` and `mistral4-eagle` need `provider-local-drafters`), without `reqwest`, `rustls`, `aws-lc-sys`, `sha2` or `fs4` (no C build; `tokenizers` stays through `candle-core`, pure Rust, and `provider-local-convert` adds cuca's direct use of it, for converting DeepSeek-V4.1 checkpoints). New additive features bring the rest back: `provider-local-download`, `provider-local-convert`, `provider-local-drafters`, `provider-local-distributed`, `provider-local-deepseek41`, `provider-local-qwen4`, and `provider-local-full` for all six (`server` enables it). Every config field still exists; a part whose feature is off fails `LocalModel::load` with `CucaError::Config` naming the feature. The K/V transfer and stage API exists only with `provider-local-distributed`: the `LocalModel` methods `kv_export`, `kv_import`, `kv_hit`, `fingerprint`, `stage_call`, `stage_stats` and `is_stage`, and the root items `KvExport`, `KvImport`, `MAX_STAGE_FRAME_BYTES`, `MAX_STAGE_STREAMS`, `STAGE_COMPUTE_HEADER`, `STAGE_STREAM_UPGRADE`, `StageReply`, `StageStats` and `StageStreamSlot`. `cuca::tls` now exists only with a feature that makes HTTPS calls (an HTTP provider, `provider-local-download`, `provider-local-distributed`, `plugin-web-search`, `plugin-mcp`), no longer with `provider-local` alone. Use `--features provider-local-full` for the previous behaviour.
- The frame wire version is 5 (a forward call can ask for a stage's residual rows): stage coordinators and workers, and K/V export and import peers, of 0.10 and 0.11 refuse each other at `open` and at K/V import.
- **Breaking:** TLS: the rustls crypto provider is now `aws-lc-rs` instead of `ring`, and the key exchange
  prefers the post-quantum hybrid X25519MLKEM768. `cuca::tls::ensure_crypto_provider` installs
  `aws-lc-rs` as the process default and still leaves an application's own provider alone; rustls
  0.23.48 or newer is required, and an application that called `rustls::crypto::ring` through
  cuca's rustls features must enable ring itself. Every HTTP feature, `plugin-mcp`,
  `provider-local-download` and `provider-local-distributed` now compile `aws-lc-sys`
  (C) instead of `ring`: a C compiler is still all a build needs on x86_64 and ARM64 Linux and
  macOS and on x86_64 Windows (no CMake, and no NASM: x86_64 Windows uses prebuilt NASM objects);
  ARM64 Windows needs clang-cl, as it did for `ring`. A clean `cargo build --features
  provider-openai` takes about 6.3 s instead of 4.1 s on 24 cores.
- `provider-local`: speculative decoding pays off on a GPU. The governor compares each mode's
  tokens over seconds of its recent rounds instead of an average of per-round speeds, so one
  rejected draft no longer turns drafting off for dozens of rounds, and it re-tests a losing
  drafter with three rounds at most every 256; with greedy decoding a GPU drafter (the in-trunk
  heads, EAGLE, the Gemma 4 assistant, plain DFlash) picks its tokens on the card and reads back
  a token and its probability per step instead of a row of logits; and a draft step whose draft
  the round would drop whatever it proposed is no longer run. A losing drafter is re-tested 16
  rounds after its first measurement, the interval doubling after each failed probe up to 256,
  and at most two speculative rounds slower than six times plain decoding are dropped as kernel
  compiles, so a drafter that is always that slow turns off. On a Radeon AI PRO R9700 (Vulkan;
  the three prompts of the drafting guide, 128-token replies) Qwen4-35B-A3B with its in-trunk
  head at 3 drafts decodes 1.08-1.11x plain over the three prompts (code prompt 1.33-1.41x),
  Qwen 3.5 0.8B's head 1.04x (code 1.28x), the Gemma 4 E2B assistant 0.98-1.05x. Output still
  equals plain greedy decoding.
- `provider-local`: on a GPU, a greedy request (temperature 0) picks its tokens on the card: after
  the LM head one launch chooses the token of every logits row (the lowest id among the largest
  values, the suppressed tokens excluded, as the host chose) and only the ids come back, for plain
  steps and speculative verification alike, instead of a row of the whole vocabulary per token
  (a megabyte for Qwen 4's 248,320 ids). Sampling with a temperature still reads the logits.
- `provider-local`: the GPU decode step enqueues fewer operations: the residual-norm and
  attention-prep launches no longer build placeholder views for the inputs a layer lacks, and the
  query heads stay in the prep launch's layout down to the decode kernel (about 0.15 ms of host
  time per step on Qwen3-0.6B).
- `local_model` example: on a GPU it sends a short warm-up request before the timed one and
  prints a `warm-up:` line, so `timing:` reports steady decoding. Its tokens per second used to
  include the first decode steps' kernel compilation (about 1.7 s on Qwen4-35B-A3B, which read
  72 instead of 98 tokens/s); the `timing:` line also says how many prompt tokens came from the
  prefix cache.
- `provider-local`: GPU prefill runs on the card's matrix cores. A prompt chunk of more than 64
  tokens decodes the quantized blocks into tiles and multiplies them with f16 inputs and f32
  sums (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
  IQ4_XS), groups a MoE layer's
  token-expert pairs by expert, runs the delta rule of a hybrid model in three launches, and lets
  Qwen 4's sparse attention pick its positions on the card. Qwen4-35B-A3B on a Radeon AI PRO
  R9700 prefills about five times faster (Vulkan: 468 to about 2,350 tokens/s for 512 tokens,
  418 to about 2,200 for 4,096). Long prompts' logits now differ from token-by-token decoding by
  f16 rounding.
- `provider-local`: on a GPU, a pass of 2 to 64 rows (a verification pass, a drafter's block,
  several sequences decoding together) reads each block of a dense weight once for up to 4 rows
  instead of once per row, in every format the kernels read, and so do a dense FFN's fused
  gate/up launch and Qwen 4's site projections; Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4, f32, Q4_K, Q5_K,
  Q6_K and IQ4_XS also decode the block once. A row's result is the same bits as alone. On a
  Radeon AI PRO R9700 (Vulkan) a pass of 8 rows went from 7.3 to 5.2-5.7 ms of GPU time on
  Qwen3.5-0.8B Q8_0 (4 rows: 4.3 to 3.7-3.9) and from 29.2 to 26.0 ms on Qwen4-35B-A3B
  UD-Q4_K_M; a single row is unchanged. The expert kernels still read each token-expert pair's
  weights alone: grouping a pass's pairs by expert measured no faster on that card, even with
  every token routed to the same experts.
- `provider-local`: a hybrid model's delta-net layers on a GPU run the recurrence of several
  sequences (each at most 64 rows: a batched decode step, verification passes decoding together)
  in one launch instead of one per sequence; each sequence's result is unchanged.
- `provider-local`: a delta-net layer whose input projections come in several dtypes (a Qwen 3.5
  Q4_K_M file's `attn_qkv`, `attn_gate`, `ssm_beta` and `ssm_alpha`) multiplies them in one GPU
  launch for up to 64 rows; `[beta | alpha]` no longer goes through burn's f32 matmul (a float
  one is held as f32 words for the matrix-vector kernel).
- `provider-local`: GPU decoding takes fewer launches per layer on every model with plain layers
  (all but Qwen 4 and DeepSeek-V4.1). A sub-block's residual add and the next RMS norm, the next
  layer's included, are one launch; an attention layer's Q/K/V biases, Q/K norms (per head or
  over the whole projection), RoPE, query scaling, Gemma 4's value norm and K/V writes are one
  launch whatever the types of its projections, also for several sequences decoding together
  (Qwen 4's attention layers too); a dense FFN's gate and up products and their activation are
  one launch. On a Radeon AI PRO R9700 (Vulkan) one sequence decodes 6 to 46 % faster (Gemma 3 1B
  4.85 to 2.63 ms per token, Gemma 4 E2B 8.81 to 4.78, OLMo 2 1B 3.78 to 2.22, Qwen 3.5 0.8B
  3.80 to 2.80, Phi-4-mini 6.98 to 5.34) and four sequences together 10 to 55 % (Qwen4-35B-A3B
  4 %). Outputs change by float rounding.
- `provider-local`: the Gemma 4 assistant on a GPU keeps a step's input row (the drafted token's
  embedding, decoded on the device from a tied head) and its hidden row on the device, reads back
  only the step's logits, and holds its F16 head as Q8_0 as the CPU does (71 MB instead of
  268 MB). A draft step on Gemma 4 E2B went from 1.41-1.46 ms to 1.04-1.05 ms on a Radeon AI PRO
  R9700 (Vulkan); its proposals change by float rounding.
- `provider-local`: Mistral Small 4's latent attention on a GPU takes four launches beside the
  products instead of a chain of burn operations: `q_a` and `kv_a` are one product, one launch
  norms the query and writes the new positions' latent rows into the cache, one absorbs `k_b`
  into the query heads, and one applies `v_b`. A tiny `mistral4` model's GPU pass went from
  0.69-0.73 ms to 0.19 ms (1 row) and from 0.72 to 0.21-0.26 ms (4 rows) on a Radeon AI PRO
  R9700 (Vulkan).
- `provider-local`: DeepSeek-V4.1 on a GPU collapses the hyper-connection streams and norms the
  result in one launch, and the projections a compressed-attention layer reads from its normed
  input are one product (a tiny model: 1.81-2.32 to 1.64-1.66 ms per pass).
- `provider-local`: on a GPU, Gemma 4's per-layer input gate is one launch, and an attention
  layer's `attn_gate` (Muse Glimmer) is stacked with its Q/K/V projections, also when the
  projections come in up to four dtypes (a llama.cpp K-quant mix's Q6_K `v`). Gemma 4 E2B Q4_0
  went from 4.57-4.62 to 4.45-4.48 ms per decode step and from 7.45 to 7.01 ms for 4 rows; a
  tiny Muse Glimmer model from 0.237 to 0.190 ms.
- Dependencies raised to their latest releases: `wasmtime` 51.0.1 (`plugin-sandbox`; 51.0.0 is
  no longer accepted; fixes ways a guest could abort the host process, among them a stale GC heap
  base pointer, and the fuel and Spectre-guard advisories of 51.0.0), `jsonschema` 0.66
  (`plugin-guardrails`: some `issues` read differently, e.g. `additionalProperties: false`
  without `properties` reports one issue naming every unexpected property, and an empty `enum` is
  named as such), `rmcp` 3.13 (`plugin-mcp`), `wide` 1.8, and in the lock file `aws-lc-rs` 1.20
  and `aws-lc-sys` 0.48 (an AES-128/192 key-schedule fix), `rustls` 0.23.49 and `tokio` 1.54.2.
  `.cargo/audit.toml` ignores the `zip` 0.6 and `zstd-safe` 5 advisories: those crates reach the
  lock file only through `burn-tch`, which no feature enables. `burn` 0.22, `cubecl`
  0.11 and `candle` `=0.11.1` are unchanged.
- `plugin-mcp` brings its own TLS (reqwest's rustls backend and `rustls`, as `plugin-web-search`
  does): `provider-local` plus `plugin-mcp` no longer fails to compile, and the Streamable HTTP
  transport no longer depends on another feature for HTTPS.
- The package license is `Apache-2.0 AND MIT`: the DFlash 2 selector and the `qwen4` draft list
  are derived from Basalt (MIT License, notice in `model/draft_vocab/LICENSE-basalt`).

### Added

- `provider-local-qwen4`: the `qwen4exp` architecture (Qwen4-35B-A3B), on the CPU and on a GPU:
  a hybrid delta-net mixture of experts with gated residual streams (low-rank gated sites mix
  several streams instead of norms), QSA sparse attention (an indexer picks the best 4-position
  groups plus the tail; its index rows live in a pool of the K/V pool's size), and a hashed
  n-gram embedding read from the file through the Engram cache (`engram_quant` sets its converted
  type). The presets `qwen4-35b-a3b-q4_k_m`, `qwen4-35b-a3b-iq4_xs` and `qwen4-35b-a3b-iq2_xxs`
  (the model plus an 11.52 GB n-gram table); conversion of `Qwen4MoeForCausalLM` checkpoints
  (`provider-local-convert`); the `qwen4` pre-tokenizer; the template's reasoning-effort levels.
  On a GPU it takes no `gpu_layers` split, no layer stages and no K/V transfer.
- `provider-local`: the in-trunk head of a Qwen 4 file (`qwen4exp`) drafts on a GPU
  (`drafter "in-trunk"` with a GPU `device`). A hybrid model on a GPU now keeps the record of a
  verification pass, so a rejected draft rolls back as on the CPU.
- `LocalModelConfig::draft_vocab` (`DraftVocab`, KDL `draft_vocab`): what the draft steps of an
  in-trunk head or a DFlash 2 drafter rank, `"prefix"` (default, the first 65,536 ids), `"full"`,
  `"qwen4"` (Basalt's Qwen 4 list, MIT License, plus the conversation's tokens it lacks) or
  `file="ids.txt"`.
- `provider-local`: the DFlash 2 drafter of Qwen4-35B-A3B (`DFlash2DraftModel`, `drafter
  "RadixArk/Qwen4-35B-A3B-Dflash2:162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"`, the download
  checked against a pinned SHA-256). A causal block drafter of five layers with learned
  convolutions that reads the rows Qwen 4 mixes for the attention of five of its layers and drafts
  up to 7 tokens per pass; a selector walks the head's 16 best tokens per position with two
  low-rank codebooks (after Basalt's `dflash2` decoder, MIT License). It runs on the CPU and on
  the model's GPU (Vulkan, ROCm), and the replies equal plain greedy decoding.
- `provider-local`: the in-trunk head of a Qwen 3.5 file drafts on a GPU (`drafter "in-trunk"`
  with a GPU `device`), and so does the head of a `qwen35moe` file, whose experts the CPU head
  does not run. On a Radeon AI PRO R9700 (Vulkan) a head step of Qwen3.5-0.8B takes 0.6-1.0 ms
  (1.8-2.0 ms on the CPU); with three drafts the code prompt decoded 1.28x faster than plain
  and the three test prompts 1.04x (76 % of drafts accepted).
- `provider-local`: plain DFlash drafters (`DFlashDraftModel`, Muse Glimmer's) run on a GPU that
  holds the whole target, with blocks that attend both ways, causally or both (`dflash.swa_causal`).
- `provider-local`: `draft_vocab` lists apply to the Gemma 4 assistant on a GPU. By default the
  assistant still ranks every token id: Gemma's ids are not numbered by frequency, and the
  65,536-id prefix cut the accepted share of drafts on Gemma 4 E2B from 75 % to 45 %.
- `provider-local`: the Gemma 4 mixture of experts (26B-A4B) runs on a GPU, with resident,
  tiered or host experts; it does not split across `shards`. A GPU load used to fail.
- `provider-local`: Mistral Small 4's EAGLE drafter runs on a GPU that holds the whole target.
  It used to fail with `the EAGLE drafter runs on the CPU only`.

### Fixed

- Balancer: before an upstream had answered a poll, a chat request naming a model answered 404
  `model_not_found` while `GET /health` answered 503 (a failed poll, such as a colocated server
  still loading, counted as knowing the upstream serves nothing), also when another upstream was
  healthy: with A serving `m1` and B still loading, a request for B's model was a 404. An
  unknown model is now a 404 only once every upstream has answered a poll and at least one is
  healthy; while some upstream has never answered, and while no upstream is healthy, it is a 503
  `no_healthy_upstream`, with the message `no healthy upstream` when none is healthy.
- `provider-local`: Qwen 3.5 MoE checkpoint conversion squeezes `shared_expert_gate` to one
  row, as the GGUF layout expects.
- `provider-local`: the speculation governor no longer drafts forever when every speculative
  round is more than six times slower than plain decoding (it dropped each as a compile), and its
  first probe of a losing drafter comes 16 rounds after the measurement, not 32.
- `provider-local`: on a GPU, a greedy draft step whose row had no finite maximum (every id
  `-inf`, NaN or suppressed) reported a NaN probability on ROCm and CUDA, which poisoned the
  governor's acceptance estimate; it is 0, as on the host.
- `provider-local`: a GPU `qwen4exp` node no longer asks a peer for K/V it cannot import
  (`imports_kv` is false): a long prompt used to fetch the rows, fail the import and prefill
  locally with a warning.
- `provider-local-convert`: a Qwen4 checkpoint whose `output_gate_type` is not `sigmoid` is
  refused with `CucaError::Config` instead of converting to a model with wrong output.
- Docs: the build requirements of the GPU features. `provider-local-vulkan` and
  `provider-local-metal` need nothing beyond Rust (no CubeCL store that compiles C, no `rc.exe`
  on Windows); `provider-local-cuda` and `provider-local-rocm` also need a C++ compiler besides
  the one-time LLVM download.
- `provider-local-rocm` (and `provider-local-cuda`, the same CubeCL code, not measured): decoding
  slowed down with every distinct request a model served, while device memory stayed flat. Gemma 4
  E2B Q4_0 on a Radeon AI PRO R9700 fell from about 180 to 27 tokens/s within 30 requests of
  shuffled prompt lengths; a repeated prompt stayed at 185 and Vulkan at 207. CubeCL 0.11's HIP and
  CUDA runtimes keep up to 4,096 launch info buffers (shapes, strides, scalars; new ones for every
  prompt length and position) in the same pool as every small tensor, and each allocation there
  walks all of them: at 43 tokens/s a 23 ms decode step held 4.9 ms of device work. On those
  devices the engine now empties that cache every 32 passes; the same 40 requests decode at
  176-181 tokens/s throughout, replies are unchanged byte for byte, and a repeated prompt costs
  about 1.5% (183 instead of 186). Vulkan and Metal are not affected.

## 0.10.0 - 2026-11-19

### Added

- `provider-local`: speculation with several running sequences. The in-trunk head, EAGLE, DFlash
  and DSpark no longer force `batching.max_sequences` to 1: each request slot keeps a drafter
  cache of its own over the shared weights (cache memory grows with `max_sequences`), and a new
  request takes the free slot whose cache shares the longest prefix with its prompt. Every
  running request drafts and verifies in the shared step. A governor per number of requests
  decoding together (1, 2, 3 to 4, 5 to 8, up to 33 to 64) drafts only where speculation measures
  a gain. Drafts never preempt a request, and no step drafts while a request prefills. The Gemma 4
  assistant drafts under the same rules.
- K/V transfer between two servers that run the same model file, so one machine prefills and
  another decodes. `kv_export` on a local model (`max_exports` 1 to 16, default 2, not with
  `shards`) serves a prompt's K/V rows; `kv_import` on a served model (`peers`, `min_tokens`
  default 1024, `timeout` default 120 s) fetches them before it generates. `POST
  /cuca/v1/kv/export` streams the frames; a request's `x-cuca-prefill` header names the peer. The
  import never fails a request: an unlisted peer, a short prompt, a replaying drafter or a failed
  exchange all prefill locally. Library: `LocalModel::kv_export`, `kv_import`, `kv_hit`,
  `tokenize`, `generate_tokens` and `fingerprint`, with `KvExportConfig`. Metrics:
  `cuca_kv_exports_total`, `cuca_kv_export_tokens_total`, `cuca_kv_export_bytes_total`,
  `cuca_kv_imports_total{outcome}`, `cuca_kv_import_tokens_total` and
  `cuca_kv_import_bytes_total`.
- Layer stages: a model's layers can run on several machines. A worker `model` node takes `stage
  first=0 layers=14` and serves `POST /cuca/v1/stage` (and `/cuca/v1/stage/{model}`, 1 GiB body
  limit, 409 `stage_mismatch`, 500 `stage_failed`); a coordinator lists `remote_stage url=...
  layers=14 [model] [api_key] [timeout]` nodes in layer order, runs the remaining layers and the
  head itself, and relays every hidden state. Workers list no model in `/v1/models`. Not with
  `shards`, `gpu_layers` or `kv_export`; the Gemma 4 assistant is the drafter a coordinator
  takes (see below for the others). A failed call fails the step and the next request reopens the workers. Library:
  `RemoteStage` and `StageRange` in `LocalModelConfig`.
- Layer-stage measurement: a coordinator counts, per remote stage, the calls, their wall time,
  the compute time the worker reports and the bytes both ways. The worker's server sends its
  engine thread's time in an `x-cuca-stage-compute-ns` response header; the network share is the
  wall time minus it, the worker's queue wait included. Library: `LocalModel::stage_stats`
  (`StageStats`), `StageReply` (what `LocalModel::stage_call` now returns instead of the bare
  frame) and `STAGE_COMPUTE_HEADER`. Metrics: `cuca_stage_calls_total{model,stage}`,
  `cuca_stage_errors_total`, `cuca_stage_retries_total`, `cuca_stage_seconds_total{part="compute|network"}`
  and `cuca_stage_bytes_total{direction}`. The stats snapshot gains `stages` per model.
- Balancer: a `disaggregate` section with `prefill` and `decode` pools. A request sent to a decode
  node carries `x-cuca-prefill` naming a prefill node, chosen by the routing policy; the balancer
  drops any such header from clients. Prefill nodes take no chat request while another healthy
  upstream serves the model. Counters: `cuca_balancer_prefill_assigned_total`,
  `cuca_balancer_prefill_unassigned_total` and `cuca_balancer_prefill_whole_total`.
- Layer stages: `remote_stage carry="f32"|"bf16"|"f16"` (default `"f32"`) sets the number type
  the hidden states travel in, to and from that worker: the residual stream, the per-layer and
  pre inputs and the mirrored K/V rows. **`bf16` and `f16` are not bit-exact**: each float is
  rounded to 8 or 11 significant bits, so the logits differ from the whole model's and an `f32`
  chain's, and a greedy reply can differ where two logits are close. `f32` stays bit-exact. `f16`
  fails the call on a finite value above 65504 instead of sending infinity. The coordinator's
  `open` names the type, the worker answers in it, and every carry names the type it is written
  in. Library: `CarryDtype` and `RemoteStage::carry`. Measured with Qwen3 0.6B (split at layer
  14) and Qwen 3.5 0.8B (12), both `q8_0` files: the bytes of a prefill call halve (883 KB to
  442 KB, 664 KB to 332 KB; the first worker receives no hidden states, so for it that is its
  replies, and token ids, block tables and headers do not shrink) and so do those of a whole
  request (2.65 MB to 1.33 MB for a 3.8 KB prompt). On loopback that changes nothing measurable
  (network share of a prefill call 0.44 to 0.46 ms at `f32`, 0.39 at `bf16`, 0.48 to 0.59 at
  `f16`, with a 5 to 8 ms outlier in some runs of each); behind a loopback proxy paced to
  1 Gbit/s (not a real link) it goes from 7.5 ms to 3.5 to 4.2 ms, and paced to 100 Mbit/s from
  69 ms to 30 to 35 ms. Quality: the largest difference of any logit from the `f32` chain's,
  until the first greedy token that differs, was 0.44 (`bf16`) and 0.55 (`f16`) on Qwen3 0.6B
  (1.7% of the largest logit) and 0.32 and 0.34 on Qwen 3.5 0.8B (1.1%). With these quantized
  weights that is the engine's own noise floor, not the carry's rounding: perturbing the `f32`
  carry by 1 part in 10^7 gives 0.47 and 0.30, because the 8-bit activation quantization of the
  matmuls re-rounds. Float-weight files were not measured. Two prompts of 64 greedy tokens
  each: Qwen3 0.6B `f16` replied as `f32` did on both, `bf16` on one (it chose other words from
  the 15th token, where the 10^-7 perturbation also diverges: a near tie, not a `bf16`
  defect); Qwen 3.5 0.8B replied differently on one prompt with both types, at the same token
  and in the same way as with the 10^-7 perturbation. The frame wire version, which stage calls
  and K/V transfer share, is 4 (3 added the number type), so a K/V export and import between
  builds of the old and new layout refuse each other too.
- Layer stages: speculation on a chain. The in-trunk head and the EAGLE drafter now pair with a
  coordinator, next to the Gemma 4 assistant: the drafter and the coordinator's last stage run on
  the CPU, the last stage keeps the token embedding table for the drafter even when the head is
  not tied to it, and a round verifies the pending token and its drafts in one call per worker, as
  a plain step costs, so an accepted draft saves a whole round trip. A rejected draft is rolled
  back on the workers by the next forward call, which carries the position to return to (`rewind`,
  next to the restore it already carries); a worker answers `open` with the rows of one pass it
  can roll back, which is how the coordinator learns that a hybrid (Qwen 3.5) or
  hyper-connection worker on the CPU can, and a worker with delta-net layers on a GPU cannot
  (the drafter is then refused). The drafts and the number accepted equal what the same drafter
  does on one node, and the reply is plain greedy decoding's, also when answers are lost and sent
  again. Qwen 3.5 0.8B Q8_0 with its in-trunk head (`draft_tokens 3`) and one worker with 12
  layers on the same machine, three runs: counting to 120 ran at 52 tokens per second without a
  drafter and at 107 to 123 with it (one node: 53 and 114 to 127), with 59% to 61% fewer worker
  calls; a story went from 48 to 52 to 55 to 56 (one node: 52 to 53, then 49 to 55).
  DFlash and DSpark stay refused (they read the hidden rows of several layers of the target, and a
  stage call returns none of a worker's). DeepSeek-V4.1 chains roll back at the model level, but
  no drafter pairs with it on a chain (the only one for it is DSpark).
- `provider-local-gpu`: a load names the GPU adapter it chose. When each GPU device opens, before
  any weight uploads (so a load that then runs out of memory still says which adapter it was
  on), the engine logs one `info` line through `tracing`, `gpu adapter: vulkan:0 = discrete #0:
  AMD Radeon AI PRO R9700`: the configured device, what its index counted and the name the
  backend reports (wgpu's adapter name on Vulkan and Metal, the device name on CUDA and ROCm,
  read through `Device::identity`). CubeCL's wgpu runtime does not hand on an adapter's type, so
  `discrete` and `integrated` come from the configured index and a plain `vulkan` or `metal`
  reports `default adapter` (`default adapter, CPU` for a software rasterizer such as llvmpipe).
  `provider-local-gpu` now owns the optional `tracing` dependency. Library: `LocalModel::gpus()`
  returns `GpuInfo` values (`device`, `name`, `software`; `backend()`, `selection()`, `Display`),
  empty on the CPU and at `gpu_layers = 0`. Server: the `model ready` log line lists them, and the
  stats snapshot gains `models[].memory.device_name` (a new field, empty when absent, so older
  snapshots and clients read it as empty; the balancer's union lists each name once).

### Changed

- MSRV and pinned toolchain are Rust 1.100 (`rust-version = "1.100"`, `rust-toolchain.toml` channel `1.100.0`).
- The frame wire version is 4 (stage `open` answers with the worker's rollback rows, and a
  forward call can carry a `rewind`): a coordinator and a worker of different builds refuse each
  other at `open`.
- Hyper-connection stages with no compressor layer return to any position of their last pass,
  odd ones too, on the CPU and the GPU: they hold no pooled pair to restore.
- The HTTP counters (`cuca_http_requests_total` and the balancer's) tell `101` apart: a connection
  upgraded to a layer-stage frame stream no longer counts as a `200`.
- Balancer: the speculation penalty is removed. An upstream with a drafter no longer adds 2 to
  its load score; speed weighting stays.
- The model server and the balancer set `TCP_NODELAY` on every accepted connection (axum leaves
  Nagle's algorithm on), so Nagle's algorithm cannot hold back a small trailing segment of a
  response, such as a layer-stage reply or one streamed token, until the peer acknowledges the
  one before it. The layer-stage client sets it explicitly (reqwest's default is on).
- Layer stages: the coordinator keeps its HTTP connection to each worker between calls instead of
  opening one per call (30 s idle timeout, one connection per worker), which cut the network
  share of a decode call from about 0.9 to 0.5 ms on loopback. A call that fails on a lost
  connection before any answer arrives (a pooled connection the worker's side closed, or a worker
  that died after running the frame) is sent again, once. Every call after `open` now carries its
  number in the session, and a worker runs a call once and answers the same number again with the
  reply it kept (one frame), so a repeat never runs a pass twice: a hybrid or hyper-connection
  model would refuse the second run. The stage wire format changed with it: coordinators and
  workers must run the same build. `LocalModel::stage_call`'s `StageReply::frame` is a `Bytes`.
- Layer stages: a step costs one call per remote stage. The restore of a hybrid model's recurrent
  state, the snapshot it takes at a block boundary and the Engram rows read ahead for the next
  prompt chunk are now part of the forward frame, where each was a call of its own (snapshot,
  restore and prefetch no longer exist as ops). The wire version is 2, which goes into the model
  fingerprint a worker checks at `open`, so a build with the old layout is refused there. With
  16-token chunks a 40-token Qwen 3.5 prompt took 7 calls for 5 steps and now takes 5, and a
  70-token DeepSeek-V4.1 prompt took 12 for 8 and now takes 8. Decode steps were one call
  already.
- Layer stages: a coordinator sends its frames over one upgraded connection to each worker
  instead of one `POST` per call. It asks `GET /cuca/v1/stage-stream` for `Upgrade: cuca-stage/1`
  (the worker checks the API key like any route; 426 without the headers, 409 for a model that
  is no layer stage, 503 beyond 8 streams per model) and then exchanges length-prefixed frames
  on the socket with no HTTP around them: a call is a blocking write and read on the
  coordinator's engine thread, and the worker's reader thread hands the frame to its engine
  thread, which writes the reply itself. A profile of the `POST` path showed the cost was not
  our code but the wake-ups between the async runtimes and HTTP stacks of both servers. On
  loopback with Qwen3 0.6B split at layer 14 the network share of a decode call went from 0.49
  to 0.19 ms (six runs of 99 calls each: 0.503, 0.510, 0.477, 0.485, 0.462, 0.512 before; 0.194,
  0.190, 0.190, 0.190, 0.182, 0.188 after). The three calls of a prefill request (an `open` and
  two passes with 880 KB replies) took about 1.1 ms of network each before and about 0.45 ms
  after, except in the runs with an unexplained 5 to 6 ms outlier (one of six before, two of
  six after). A connection lost before any answer is replaced and the frame sent again once, as
  over `POST`. An `https://` URL, a worker that does not know the route (an older cuca) or a
  proxy that drops `Upgrade` gets the `POST` route as before, so no configuration changes and
  the frame layout is unchanged (wire version 2). The byte counters count frame bytes on both
  paths. The model server now accepts connections through its own listener, whose IO hands its
  socket over when a stream upgrades the connection; `hyper` becomes a direct dependency of
  `server` (axum's own). A frame on the stream is limited to 1 GiB before it is read, and a
  stream idle for 5 minutes is closed.

### Fixed

- Layer stages: a CPU coordinator and a GPU worker (or the reverse) failed at `open` with default
  settings, `kv_tokens is 12288 here and 16384 at the caller`, because the K/V pool defaulted to
  twice `context_length` on the CPU and to a context plus at most 4,096 positions on a GPU. A
  model with `stage` or `remote_stage` now resolves an unset `batching.kv_tokens` the same on every
  device (a context plus at most 4,096 positions), so nodes that set nothing open each other. A
  CPU-only chain holds that size instead of twice the context; set `kv_tokens` on every node for
  more. The worker's `open` check also relaxes from equal to at-least: `kv_tokens`,
  `max_sequences` and the step size of a worker must be no smaller than the coordinator's (its
  block tables and slots index them), and a worker that holds less names the key
  (`batching.kv_tokens is N here and M at the caller`). `context_length` stays an exact match.
- `provider-local-rocm`: `cuca run` (and any program that returns from `main` right after dropping
  a model) aborted at exit with `pure virtual method called` (status 134, sometimes 139 with a
  segmentation fault). The engine thread gave the device memory back through the CubeCL device
  thread (`hipFree`) while the process ran HIP's exit handlers. Dropping the last clone of a
  `LocalModel` now waits (at most 10 s) until the engine thread has dropped its engine, so the
  device is released before the caller goes on. A load cancelled by a shutdown signal is covered
  too: the load thread stops before it opens the device, and when it has begun to open it the
  cancelled load waits (at most 30 s) for it to drop what it built. A clone dropped on the engine
  thread itself does not wait. `cuca run` also stops every model's engine explicitly when the HTTP
  server has stopped (a reply still streaming at the signal ends with an error), because open
  connections and layer-stage streams can hold clones past that point. Cost: a drop of the last
  clone of a model whose reply is still unread on the dropping thread can take up to the 10 s
  bound. Vulkan and the CPU were not affected; the fix is not tied to a backend.

## 0.9.1 - 2026-11-15

### Added

- A file with both a `serve` and a `balance` section runs both in one process on two listeners.
  The local server becomes the balancer's first upstream (on the loopback address when it binds
  every interface); `balance.upstreams` adds other machines' servers and may be omitted. Such a
  file is refused for a `serve.listen` with port 0, one address for both listeners, and a
  `balance.upstream_api_key` that differs from `serve.api_key`. When either side stops, the
  other shuts down. `BalancerConfig::add_local_upstream` is the library half.
- Stats API: a model with a drafter reports `drafter` (`source`, `draft_tokens`, and the window's
  `acceptance_ratio`). `ModelSpec::drafter_label` gives the source label.
- Balancer: an upstream whose snapshot shows a drafter for the model and that already has a
  request adds 2 to its load score, since a second request switches speculation off. Candidates
  are weighted by speed (`1 / latency.itl.mean` from each upstream's snapshot): a slower one
  scores `(score + 1) * fastest / speed - 1`.

### Changed

- **Breaking:** `cuca serve` and `cuca balance` are replaced by `cuca run --config <FILE>`, which
  starts the sections the file has: `serve`, `balance`, or both. `cuca tui` is unchanged. A file
  with neither section is an error.
- **Breaking:** the library's `cuca::server::serve`, `cuca::server::balance`,
  `CucaConfig::into_serve` and `CucaConfig::into_balance` are replaced by
  `cuca::server::run(Option<ServerConfig>, Option<BalancerConfig>)`; read the sections from the
  public `CucaConfig` fields.

## 0.9.0 - 2026-11-15

### Added

- `provider-local`: every llama.cpp weight format runs natively on the CPU and on a GPU, in the
  file's own blocks: the K-quants Q2_K to Q6_K and Q8_K, the I-quants IQ1_S, IQ1_M, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, the ternary TQ1_0 and TQ2_0, and NVFP4, beside
  the legacy formats and MXFP4. The I-quant, TQ and NVFP4 files did not load before. Decoding is
  bit-exact to ggml (checked against gguf-py fixtures for every type).
- `provider-local`: the GPU keeps K-quant weights at the file's size instead of converting them to
  Q8_0 at load: a Q4_K_M Qwen 3 0.6B uploads 392 MB of weights instead of 633 MB. Only Q8_1 is
  still converted.
- `provider-local`: the checkpoint converter writes llama.cpp's K-quant mixes: `convert quant`
  takes `q4_k_s`, `q4_k_m`, `q5_k_m` and `q6_k`, with llama.cpp's per-tensor type rules and
  ggml's reference quantizers (no importance matrix). DeepSeek-V4.1 applies them to its dense
  weights and keeps MXFP4 experts.
- Presets `gemma4-e2b-q4_k_m`, `gemma4-e2b-iq4_xs`, `qwen3-0.6b-q4_k_m`, `qwen3-0.6b-iq4_xs`,
  `qwen3-30b-a3b-q4_k_m` and `qwen3-30b-a3b-iq2_xxs` (unsloth files; the Gemma ones pin Google's
  chat template).

### Changed

- Dependencies raised to their latest releases: `candle-core` and `candle-nn` `=0.11.1`,
  `tokenizers` 0.23 (now the one copy candle also compiles), `minijinja` and `minijinja-contrib`
  3.1, `wasmtime` 50, `jsonschema` 0.61, `opentelemetry` and `opentelemetry_sdk` 0.33, `ctor`
  1.0.14.
- `provider-local`: every quantized matrix on the CPU runs on the crate's batch-invariant
  row-batched kernel; candle multiplies only float weights. Replies of K-quant models differ in
  the last bits from 0.8.1. Prefill of a Q4_K_M model is about 10% faster, decode unchanged.
- `provider-local`: a quantized token embedding stays quantized in memory; only the looked-up rows
  are decoded.
- `provider-local`: chat templates render with minijinja 3 without its `serde` feature; JSON
  numbers convert natively and the `tojson` filter keeps serde_json's number layout.
- Faster builds for cuca and the crates that depend on it:
  - TLS uses rustls with the `ring` crypto provider instead of `aws-lc-rs`, so no build compiles
    `aws-lc-sys` (C, CMake, NASM) any more. reqwest is built with `rustls-no-provider`; the new
    `cuca::tls::ensure_crypto_provider` installs `ring` as the process default unless one is set,
    and cuca calls it before it builds any client. **Breaking for consumers** that build their own
    `reqwest::Client` without enabling a reqwest TLS feature themselves: call
    `cuca::tls::ensure_crypto_provider()` first, or reqwest panics with "No rustls crypto provider
    is configured".
  - `provider-local` no longer depends on `sysinfo`: the converter's free-space check uses `fs4`.
    `tokenizers` uses its pure-Rust `fancy-regex` engine, the one candle selects, so `onig_sys` is
    no longer compiled.
  - `plugin-sandbox` builds wasmtime without its default features: only the core-module runtime
    with Cranelift, GC and threads; no cache, component model, async fibers or profiling.
- **Breaking**: the system sampler moved out of `server` into the new `sysmon` feature.
  `cuca::server::sysmon::SystemSampler` is now `cuca::sysmon::SystemSampler`, and `SystemSnapshot`,
  `CpuStats`, `MemoryStats`, `DiskStats`, `DiskIo`, `GpuStats` and `ProcessStats` moved from
  `cuca::server::stats` to `cuca::sysmon`. `server` turns `sysmon` on; a consumer that wants only the
  sampler enables `sysmon` and no longer compiles axum, clap or the local engine. The stats API's
  JSON is unchanged.
- This repository's dev profile keeps no debug info for dependencies and line tables for cuca,
  and links with `rust-lld` on Windows (`.cargo/config.toml`). Neither applies to dependents.

### Fixed

- `plugin-session-log`: on Windows, `FileBackend` writes a forked session (`s:fork:...`) to its
  own file. The `:` in the id made Windows write the branch into an NTFS alternate data stream
  that replay could not open; reserved characters and `%` are now written as `%XX` in the file
  name on Windows only.

## 0.8.1 - 2026-11-14

### Changed

- Documentation site rewritten for first-time readers: plainer pages, SVG diagrams for the main
  flows, and no development data. The local provider section gains *How it works* and *Run
  DeepSeek-V4.1* pages; its tokenizer, chat template and checkpoint pages merge into *Choose a
  model*, *Requests, thinking and tool calls* and *Model files and downloads*.
- The docs name both model formats the local engine loads: a GGUF file or a Hugging Face
  safetensors checkpoint.
- Docs styling: tables fit the content column, inline code has its own colour, and KDL samples are
  highlighted.
- `Cargo.lock` is no longer tracked.

### Fixed

- `provider-local`: `candle-core` and `candle-nn` are pinned to `=0.11.0`. candle 0.11.1 changes
  its CPU kernels so a row's output depends on the batch and the prefill chunking, which broke the
  engine's bit-for-bit batch invariance (Qwen 3.5 hybrid and mixed-dtype models).
- `plugin-mcp`: uses rmcp's `ClientConfig` and `ServerConfig`, which replace the deprecated
  `ClientInfo` and `ServerInfo` aliases; the rmcp requirement is now 3.10.

## 0.8.0 - 2026-11-14

### Added

- `provider-local`: Gemma 4 26B-A4B, the mixture-of-experts Gemma 4 (`gemma4` GGUF with
  `gemma4.expert_count` above 0), on the CPU engine, with resident or tiered experts, and the preset
  `gemma4-26b-a4b-q4_0` (`ggml-org/gemma-4-26B-A4B-it-GGUF`, Q4_0, 14.62 GB, pinned to a commit and
  SHA-256). A `gemma4` file with experts used to fail with ``"`gemma4` checkpoints with experts are
  not supported"``; the loader now reads it through two `Behavior` flags, `moe_if_experts` (the file
  decides whether the FFN is a mixture of experts) and `dual_branch_moe` (every layer keeps a dense
  gated GELU FFN beside the routed experts, each branch with its own norms, a router that reads
  `rmsnorm(x) * ffn_gate_inp.scale / sqrt(n_embd)`, and a per-expert `ffn_down_exps.scale` on the
  routing weights), and `LayerLayout::v_from_k` takes the values of a layer without `attn_v` from its
  key projection (the full-attention layers). Dense Gemma 4 E2B and E4B load as before. The GPU
  engine rejects the model with a `CucaError::Provider` that says it runs on the CPU engine only,
  and the checkpoint converter still refuses the Gemma 4 mixture of experts. A tiny release-format
  file (`TinyGemma4Moe`) matches transformers' `Gemma4ForCausalLM` to 7.6e-6 in logits with exact
  f32 weights and eleven perturbed references (a dropped per-expert scale, router scale, K-as-V,
  value norm and others) each differ by 0.65 or more. The real file on the CPU agrees with llama.cpp
  on the chat template, the prompt ids and the chat answer; its log-probabilities sit within 0.31 of
  llama.cpp's after 16 tokens, about what llama.cpp moves against itself when its K/V cache is f32
  and flash attention is off (0.15 to 1.87), and the first 6 layers agree to 0.012. It passes the
  live suite resident and with 6 GiB of tiered expert RAM. On a Ryzen 9 9950X3D2 under other load it loads in
  about 6 s, decodes at about 10 tokens per second, prefills about 56 tokens per second (llama.cpp
  on the same machine: 15 and 165), and holds 13.8 GiB resident (7.8 GiB with 6 GiB of tiered RAM).
- `provider-local`: DeepSeek-V4.1 (`deepseek41`, DeepSeek-V4.1-Flash-1017 with FP8 dense and FP4
  expert weights) on the CPU engine and on one GPU. The generic loader reads it
  through `Behavior` flags: hyper-connection residual streams, latent attention with a per-head sink
  and a sliding window, compressed sparse attention (compressors, an indexer with hierarchical
  candidate blocks, cache source layers, FP8 and FP4 simulated quantization of the cached rows,
  grouped output projection), per-layer Engram token embeddings, a `sqrtsoftplus` router with a
  selection bias and SwiGLU clamps, and MXFP4 experts through the row-batched kernel
  (`model/qmm.rs`). The K/V pools gain compressed groups whose blocks span `16 * ratio` tokens. The
  GPU engine runs it with CubeCL kernels (`hc_kernel.rs`, `csa_kernel.rs`, `topk_kernel.rs`,
  `qdq_kernel.rs`, MXFP4 experts in `moe_kernel.rs`); experts can be host-tiered
  (`ExpertPlacement::Tiered` with `device_bytes = 0`), `gpu_layers` is accepted at cuts that keep
  every cache source with its readers, and tensor parallelism is rejected. The CPU engine is checked
  against a torch oracle on a tiny release-format checkpoint, and the GPU engine against the CPU
  engine on tiny synthetic models. The real DeepSeek-V4.1-Flash-1017 (default-precision set, experts
  tiered from an HDD-class volume) matches a torch streaming oracle on 16 prompt tokens in one pass,
  on the CPU (top-1 equal at 15 of 16 positions with the quantizers off, KL 8.9e-8 at the last
  position) and on Vulkan (same top-1 count, KL 1.9e-8), answers `Paris` and `72` to short chat
  prompts on both, and passes eight scenarios of the live suite on the CPU. It decodes at about 0.2
  tokens/s on either engine because the experts stream from disk.
- `provider-local`: `EngramCache` (`LocalModelConfig::engram`: `ram_bytes`, `reader_threads`)
  bounds the Engram reader. The table (209 GB at the default Q8_0) stays in the GGUF;
  `reader_threads` reader threads (1 to 64, default 16) fetch the distinct rows of each pass, and an LRU cache of
  `ram_bytes` bytes (1 MiB to 1 TiB, default 4 GiB, 48 bytes of bookkeeping per row counted) evicts the
  least recently used row at the bound. `LocalModel::engram_stats` returns `EngramStats` (lookups,
  cache hits, disk reads, bytes read, resident rows and bytes, capacity). Both engines prefetch the
  rows of a pass at its entry and of the next prefill chunk, and a model split by `gpu_layers` opens
  one table, one cache and one set of counters for both halves.
- `provider-local`: the DSpark block drafter of DeepSeek-V4.1 (a `dflash` GGUF with
  `dflash.hyper_connection.count`): stages of the target's own block kind, drafting a block of
  5 tokens per round with a Markov head and a confidence head, through `DrafterSource::File`.
  Speculative output equals plain greedy output. On the real target (CPU, one prompt) 5 of 15
  drafts were accepted and there was no speedup, since decoding is disk bound.
- `provider-local`: the GGUF reader is the crate's own (`src/provider/local/gguf/`). It reads the
  dtypes MXFP4, IQ4_NL and I8 beside candle's, keeps an unknown dtype id until its tensor is asked
  for, and opens a split set (`<base>-00001-of-0000N.gguf`) natively. Row decoding handles F32, F16,
  BF16, the legacy quantizations, IQ4_NL, MXFP4 and I8 in place.
- `provider-local`: the DeepSeek-V4.1 checkpoint converts once, in pure Rust, to a cached split set
  (`model-<quant>-00001-of-00003.gguf` holds the metadata, `-00002-` the backbone, `-00003-` the
  Engram table; two parts for a model without Engram layers) and its DSpark stages to
  `dspark-model-<quant>.gguf`. Matrices follow `quant` (dense FP8 becomes Q8_0 at the default), FP4
  experts are repacked to native MXFP4, `quant = f16` dequantizes exactly, and hyper-connection,
  router, sink and norm tensors stay
  F32. `ConvertConfig` gains `engram_quant` (`EngramQuant`: `Q8_0` by default, `Q4_0`, `Bf16`); a
  non-default value adds `-engram-<name>` to the cached file name. The conversion checks the free
  space of the output volume first and fails with a `CucaError::Config` naming the sizes. The
  converter is checked against the tiny torch oracle (bit-exact tensors and metadata) and its
  output on the full release checkpoint against the published ggml-org headers.
- `provider-local`: the builtin chat template `deepseek-v41`, DeepSeek's DSML tool-call syntax
  (`ToolSyntax::Dsml`, parsed by `parse_dsml_calls`), thinking on by default with `reasoning_budget`
  (`low` for a minimal or low effort, `high` for medium and above), the pre-tokenizers `joyai-llm`
  and `deepseek-v3` (a three-stage split chain), and JSON maps that keep the caller's key order
  (`serde_json/preserve_order` under `provider-local`).
- `provider-local` depends on `tokenizers` 0.22 (`onig`, already compiled for candle) for the
  converter's Engram token-map normalizers only, and on `sysinfo` for the converter's free-space
  check. The engine's tokenizer stays hand-written.
- `server` feature and the `cuca` binary (`src/bin/cuca.rs`, `required-features = ["server"]`) with
  `cuca serve`: an OpenAI-compatible HTTP server over `provider-local`, as vLLM and llama.cpp's
  server speak it. `cuca serve` and `cuca balance` take one option, `--config <FILE>` (default
  `cuca.kdl`); the file (`examples/configs/cuca.kdl`, `cuca::server::CucaConfig`) has the sections
  `log` (`format`, `level`), `serve` and `balance`, and an unknown key is an error. `serve` loads
  one or more `model` nodes concurrently, each a `LocalModelConfig` (a preset, a GGUF path or
  Hugging Face file, a checkpoint) named by its argument, and serves
  `GET /health` (503 until every model is ready), `/version`, `/v1/models` (with `max_model_len`),
  `POST /v1/chat/completions` (text, reasoning, tools, SSE with `include_usage`, exact usage with
  cached prompt tokens, `finish_reason` `stop`, `length` or `tool_calls`) and `/metrics`.
  Parameters the engine cannot honour (`n` above 1, `logprobs`, penalties, `logit_bias`,
  `response_format`, image parts) are a 400 naming the field; `/v1/completions` is not served.
  `api_key` requires a bearer key on every route but `/health`. Every request has an
  `x-request-id`, a tracing span and an access log line (`log format="json"`).
  A client disconnect stops the generation. Library entry points are in `cuca::server`
  (`serve`, `CucaConfig`, `ServerConfig`, `ModelSpec`, `ServerError`).
- `cuca balance`: a load balancer over several `cuca serve` instances. Routing policies are
  `prefix-affinity` (default: rendezvous hashing of the model and the prompt prefix, with a fall back
  to the least-loaded upstream above `2 * min_score + 2`), `least-loaded` and `round-robin`. Upstreams
  are polled for `/health`, `/v1/models` and the stats API; a connect error or a 5xx before the first
  byte ejects an upstream at once; requests retry at most twice on a connect error or a 503 before any
  body byte. Responses stream through unchanged, a client disconnect reaches the upstream, and the
  balancer serves `/health`, `/v1/models` (union), `/metrics` and its own stats API.
- `cuca tui` (`server-tui` feature, `ratatui` and `crossterm`): a live terminal view of a server or a
  balancer with resources, latency percentiles, the ranked reasons for the latency and a model or
  upstream list; Enter drills into an upstream's own view.
- Stats API (`stats_api #true`): `GET /cuca/v1/stats` and `GET /cuca/v1/stats/stream` (SSE, one snapshot per
  second, `?interval_ms=` 250 to 10000) serve a `StatsSnapshot` (`cuca::server::stats`, serde
  types shared by the balancer and the TUI): node identity, per-model engine state, K/V pool, rates,
  memory, windowed latency percentiles, requests, the machine, ranked `Diagnosis` entries with
  evidence, and for a balancer the upstreams with their nested snapshots. Diagnosis causes cover
  queue saturation, K/V pressure, preemptions, prefill, batching, step time growth, CPU, memory
  paging, VRAM, GPU, disk reads and slow clients, and for a balancer no healthy upstream, a down,
  saturated or slow upstream and load imbalance.
- `GET /metrics`: hand-written Prometheus text with per-model request counters by status, TTFT,
  inter-token, end to end and queue histograms, token counters, engine gauges and counters, and the
  machine's CPU, memory, swap and paging, disk and GPU series; the balancer exports its own
  `cuca_balancer_*` series.
- System sampler (`cuca::server::sysmon`): one thread samples CPU, RAM, swap and paging rates, disks,
  this process and GPUs every second (`sysinfo`; WMI and the registry on Windows; `sysfs`, `fdinfo`
  and NVML on Linux; `ioreg` on macOS). Only the Windows sampler has run; the Linux and macOS
  samplers are compile-checked.
- `provider-local`: `LocalModel::generate` runs one request without a `CucaClient` and returns a
  `LocalGeneration` stream whose `report()` is a `GenerationReport` (exact `usage`, `prompt_cache`,
  `finish_reason` `stop` or `length`, `queue_secs`). `LocalModel::context_length` and
  `weights_file_bytes` are new accessors.
- `ServingStats` gains `max_sequences`, `used_blocks`, `total_blocks`, `prefill_rows`,
  `generated_tokens`, `admissions`, `queue_wait_ns`, `step_ns`, `last_step_ns` and `last_step_rows`,
  all atomics on the engine thread.
- `config-kdl` feature and the `cuca::config` module: a KDL document becomes a `ConfigValue` tree
  that any `Deserialize` structure reads (`load_kdl_file`, `load_kdl_str`, `from_kdl_str`,
  `from_kdl_str_with_vars`), with the field adapters `one_or_many`, `from_str`, `size` (`4g`) and
  `duration` (`60s`). `${VAR}` and `${VAR:-default}` placeholders resolve against a top-level
  `variables` block, then the environment. `provider-local` and `server` enable it; it adds the
  `kdl` dependency.
- `LocalModelConfig` and every type in it implement `Deserialize`: a KDL file's keys are the field
  names (`examples/configs/local_model.kdl`). New field `chat_template_file` (a Jinja file;
  `chat_template` wins over it, it wins over a preset's template) and `Display` for `LocalDevice`.
- The tests read one gitignored `cuca-test.kdl` at the repository root instead of environment
  variables (`cuca-test.example.kdl` lists every key). Without the file every live test skips; the
  llama.cpp suites read it only with `config-kdl` among the `--features`.

### Changed

- `provider-local`: a split GGUF set is no longer merged. `ModelSource::File` naming any part opens
  the set from its parts, which are looked for next to the named file and in
  `LocalModelConfig::shard_dirs` (new), and a Hugging Face source whose file is a split name
  downloads every part into the cache and keeps them there. A split model needs its own size on
  disk and no more.
- `provider-local`: the row-batched quantized matmul (`model/qmm.rs`) decodes four weight rows once
  into `i16` lane pairs and multiply-adds them against every activation tile through `wide`
  (`provider-local` now owns that dependency), and quantizes the activations over the pool. Its
  results are unchanged bit for bit and a test checks them against the scalar definition. A
  2,014-token prompt on the real DeepSeek-V4.1-Flash-1017 from an SSD prefills in 147.4 s against
  276.1 s on the CPU; one MXFP4 expert matrix of 41 rows takes 0.84 ms against 4.96 ms.
- `provider-local`: the expert loader reads missing experts that are adjacent in the file as one run
  of up to 4 per matrix (layers that store their experts expert after expert; the bytes, counters and
  budgets are the single reads'). Cold expert reads from the SSD rise from 3.41 to 3.50 GB/s.
- The examples take their settings as flags: `--base-url` (default `http://127.0.0.1:1234/v1`) and
  `--model` (default `google/gemma-4-e4b`); `speculative` takes `--fast-model` and `--slow-model`,
  `web_search` also `--search-api-key` and `--search-base-url`, and `local_model` takes `--config`
  (a `LocalModelConfig` KDL file, `examples/configs/local_model.kdl`), `--prompt`, `--max-tokens`,
  `--temperature` and `--thinking off`.
- `LocalModelConfig::cache_dir` set to `None` is the platform cache directory, and `hf_token` set to
  `None` or an empty string is anonymous access; the library no longer reads `CUCA_CACHE_DIR` or
  `HF_TOKEN`.
- Internal simplification across the crate (shared SSE stream loop and HTTP error handling for the
  providers, shared server and balancer helpers, de-duplicated plugin, engine and converter code);
  no public API, numeric or file-format change. A converter that fails to rename its output now also
  removes the partial file.

### Removed

- Every environment variable that configured cuca: the library's `CUCA_CACHE_DIR` and `HF_TOKEN`;
  the `cuca` binary's `CUCA_API_KEY`, `CUCA_UPSTREAM_API_KEY` and `RUST_LOG`; the examples'
  `CUCA_BASE_URL`, `CUCA_MODEL`, `CUCA_FAST_MODEL`, `CUCA_SLOW_MODEL`, `CUCA_SEARCH_API_KEY` and
  `CUCA_SEARCH_BASE_URL`; the tests' `CUCA_REQUIRE_LIVE` and every `CUCA_LOCAL_*`, `CUCA_DS41_*`,
  `CUCA_TOK_*`, `CUCA_CONVERT_PROBE` and `CUCA_MISTRAL4_GGUF`. The only environment read left is a
  `${VAR}` placeholder a KDL file writes, and the platform cache directory.
- The compact string forms of the local configuration: `FromStr` for `BatchingConfig`
  (`seqs=4,kv=16384`), `EngramCache` (`ram=2g,threads=8`) and `ExpertPlacement` (`tiered:ram=4g`),
  and `LocalModelConfig::set_devices` (`vulkan:0+vulkan:1`; set `device` and `shards`). `FromStr`
  stays on `ModelSource`, `LocalDevice`, `WeightQuant` and `EngramQuant`.
- The `cuca serve` and `cuca balance` command line options (`--model`, `--device`, `--context-length`,
  `--batching`, `--experts`, `--gpu-layers`, `--cache-dir`, `--listen`, `--api-key`, `--stats-api`,
  `--upstream`, `--upstream-api-key`, `--policy`, `--health-interval-ms`, `--log-format`,
  `--log-level`) and the TOML `--config` file with its `[[model]]` and `[balancer]` tables. Each is a
  key of the KDL file, which `--config` now names. `cuca tui` keeps `--url`, `--api-key` and
  `--interval-ms`.
- The `toml` dependency and clap's `env` feature.

### Fixed

- `provider-local-*`: the GPU kernels allocate their outputs contiguously (`empty_device_contiguous_dtype`).
  A HIP tensor pads its rows to the device's pitch, which the kernels' linear indexing ignored;
  on ROCm (Windows, RX 9070 XT) 21 of 37 `model::gpu` tests failed before, and 38 pass after (four of
  them real-model tests that need `oracle { ds41 { real_dir } }`). `provider-local-rocm` builds and runs on
  Windows with the DLLs of AMD's ROCm 10.1.0 tarball (docs: `ROCm on Windows`, with the install steps
  and the `hipconfig` build caveat); a missing HIP runtime now names `ROCM_PATH`/`HIP_PATH` and
  `HIP_DEVICE_LIB_PATH` in its error.
- `gpu_moe_one_row_experts_match_single_tokens`: its router rows are scaled apart. Rows of equal
  weights gave eight experts equal logits, and the last bit of a four-row and a one-row matmul chose
  different experts for the last slot, so the test failed in 2 of 3 runs on ROCm.
- New gated test `real_model_on_the_gpu_production_paths_match_the_oracle` runs the real model
  through the engine's own paths (inexact, token by token, last-position logits, chunks, the
  engine's sizing).

## 0.7.0 - 2026-11-07

### Added

- `UnifiedRequest` has the per request fields `top_p`, `top_k`, `seed` and `stop` (`set_top_p`,
  `set_top_k`, `set_seed`, `add_stop`). Every provider sends them under its own keys: `top_p`,
  `seed` and `stop` on OpenAI-compatible routes (plus `top_k` on llama.cpp, vLLM and LM Studio),
  `top_p`, `top_k` and `stop_sequences` on Anthropic, `topP`, `topK`, `seed` and `stopSequences` in
  Gemini's `generationConfig`, and all four on llama.cpp's native route and in the local engine. A
  backend without an equivalent fails with `CucaError::Config`: `top_k` on OpenAI, DeepSeek's native
  route and custom endpoints, `seed` on Anthropic and DeepSeek's Anthropic bridge. Breaking: a
  `UnifiedRequest { .. }` struct literal must add the four fields (serde defaults keep stored JSON
  loading), and the `PromptCache` digest includes them, so every key changes and importing a
  snapshot exported by 0.6.2 fails with `PromptCacheError::Validation`.
- `provider-local`: Hugging Face checkpoints load without a GGUF. `ModelSource::Checkpoint { repo,
  revision }` (parsed from `repo:revision`) and `ModelSource::Dir(path)` are converted once, in
  process and in pure Rust, to a GGUF cached under `<cache>/converted/`, by a port of llama.cpp's
  `convert_hf_to_gguf.py` that covers every engine architecture. `LocalModelConfig::convert`
  (`ConvertConfig { quant: WeightQuant }`: `F16`, `Q8_0` by default, `Q4_0`) picks the precision,
  and `on_download_progress` reports the tensors written. Breaking: `ModelSource` gains the variants
  `Checkpoint` and `Dir`.
- `provider-local`: split GGUF files (`llama-gguf-split`, `<base>-00001-of-0000N.gguf`) load.
  `ModelSource::File` naming any part merges the set into one GGUF under `<cache>/merged/`, and a
  Hugging Face source whose file is a split name downloads and verifies every part, merges them
  into `<base>.gguf` and deletes the parts; the merge needs about twice the model's size free and
  `on_download_progress` reports it. Breaking: `ModelSource::HuggingFace` gains `parts:
  Vec<ModelPart>` and `ModelPreset` gains `parts: &[PresetPart]`, set for
  `mistral-small-4-119b-q4_0`.
- `provider-local-gpu`: tensor parallelism. `LocalModelConfig::shards` (or
  `LocalModelConfig::set_devices("cuda:0+cuda:1")`) splits a model over `1 + shards.len()` GPUs of
  one backend: attention heads and FFN widths are divided evenly, each device holds its slice of the
  weights and of the K/V pools, and the partial outputs are summed twice per layer. The sum runs on
  NCCL for distinct CUDA devices on Linux (compile-checked, not run) and host-staged in a fixed
  order everywhere else, so runs are deterministic, and a device may repeat (`vulkan:0+vulkan:0`).
  The load fails with `CucaError::Config` for a drafter, tiered or host experts, delta-net layers
  (`qwen35`, `qwen35moe`), latent attention (`mistral4`), full-width Q/K norms (`olmo2`, `olmoe`)
  and models whose head count or widths do not divide.
- `provider-local-gpu`: `LocalModelConfig::gpu_layers` (llama.cpp's `-ngl`) runs the last `n`
  layers and the LM head on the GPU and the first layers and the embeddings on the CPU, so the
  hidden state crosses once per forward pass. Each layer's K/V pool and recurrent state live on its
  layer's device, tiered experts split between the two halves, and `LocalModel::layer_split()`
  returns `(layers on the GPU, layers in all)`. The load fails with `CucaError::Config` on the CPU
  device or combined with `shards` or a drafter.
- `provider-local-gpu`: `ExpertPlacement::Host { layers }` (`host`, `host:layers=<n>`; llama.cpp's
  `--cpu-moe` and `--n-cpu-moe`) keeps the routed experts of the MoE layers in host RAM and computes
  them on the CPU while the GPU runs the rest, with one readback and one upload per MoE layer per
  pass. It needs a GPU device and a mixture of experts model and does not combine with tiered
  experts or `shards`. Breaking: `ExpertPlacement` gains the variant `Host`.
- `provider-local`: Muse Glimmer 30B (`muse-glimmer`, preset `muse-glimmer-30b-q4_0`, Q4_0 from
  `bartowski/Muse-Glimmer-30B-GGUF`) on the CPU and the GPU engine: a dense decoder with sliding
  window and full attention layers and a sigmoid attention gate per layer. The output parser reads
  its channel protocol (a message addressed to `self` becomes `Thinking`, one addressed to `user`
  text, any other recipient a tool call), and `ThinkingEffort` selects the template's
  `reasoning_strength`; the model cannot switch reasoning off, so `can_disable_thinking` is false.
  The converter reads `MuseGlimmerForConditionalGeneration` checkpoints.
- `provider-local`: Ministral 3 and Devstral Small 2 (`mistral3`; presets
  `ministral3-3b-reasoning-q4_0` and `ministral3-3b-instruct-q4_0`, Q4_0 from bartowski) on the CPU
  and the GPU engine: the `llama` graph with YaRN and the Llama 4 query scaling
  (`attention.temperature_scale`, over the YaRN original context length). The converter reads
  `Ministral3ForCausalLM` and `Mistral3ForConditionalGeneration` with a `ministral3` or `mistral`
  text model (Mistral Small 3.1 and 3.2, Magistral 2509) and writes `mistral3`.
- `provider-local`: Mistral Small 4 (`mistral4`, preset `mistral-small-4-119b-q4_0`, bartowski's
  two part Q4_0) on the CPU and the GPU engine, with resident, tiered or (on a GPU) host experts. It
  uses multi-head latent attention (one `kv_lora + rot` row of 320 floats per position and layer,
  1,280 bytes, the value being a prefix of the key row), fused gate/up experts, an ungated shared
  expert, `expert_weights_scale` and leading dense blocks. Tensor parallelism rejects it.
- `provider-local`: the output parser reads Mistral's reasoning markers `[THINK]` and `[/THINK]` and
  its tool syntax `[TOOL_CALLS]name[ARGS]{json}`, detected from the chat template and the
  vocabulary (Mistral Small 3.2 and 4, Devstral, Ministral 3). A call has no closing marker and ends
  at the next opener or at the end of the reply, and `[CALL_ID]id` becomes the call's id. A template
  that reads `reasoning_effort` (`none` or `high`) is driven by the request's thinking setting.
- `provider-local`: the checkpoint converter reads Mistral Small 4 (`Mistral3ForConditionalGeneration`
  with a `mistral4` text model, written in llama.cpp's `mistral4` layout) and `MistralForCausalLM`
  (as `llama`). `F8_E4M3` weights are dequantized while converting (times their `*_scale_inv`, per
  tensor or per expert) and written at the chosen precision; block scaled FP8 is refused up front.
  The `tokenizer.ggml.pre` name follows llama.cpp's probe-text hash table when the engine implements
  it (`pixtral` for Mistral Small 4).
- `provider-local`: the `tekken` pre-tokenizer (Mistral Nemo, Pixtral, Mistral Small 3 and 4); the
  name `pixtral` selects it, with `ignore_merges` and a default BOS. Checkpoints that ship only
  `tekken.json` (Mistral Small 3.0 to 3.2, Magistral, Devstral Small) convert as llama.cpp's
  `MistralVocab` path does: the ranked byte vocabulary becomes a `gpt2` vocabulary with the `tekken`
  pre-tokenizer and rebuilt merges, and the chat template is the one llama.cpp bundles for tokenizer
  version v11 or v13, or the name `mistral-v7-tekken` for v7. Any other tokenizer version is
  refused.
- `provider-local`: `LocalModelConfig::chat_template` replaces the GGUF's chat template (llama.cpp's
  `--chat-template-file`, vLLM's `--chat-template`); the reasoning markers, tool syntax and end of
  turn tokens follow it, and a template that does not compile or cannot render a one message
  conversation fails `LocalModel::load` with `CucaError::Config`. A preset pins one with
  `ModelPreset::template` (`PresetTemplate { repo, revision, file, sha256 }`, downloaded and verified
  like a model file): `ministral3-3b-reasoning-q4_0`, `ministral3-3b-instruct-q4_0` and
  `muse-glimmer-30b-q4_0` pin the `chat_template.jinja` of the model's own repository, and
  `CUCA_LOCAL_CHAT_TEMPLATE=<path>` sets one in `examples/local_model.rs`. Breaking:
  `ModelSource::HuggingFace` gains `template: Option<Box<ModelTemplate>>` and `ModelPreset` gains
  `template`.
- `provider-local`: llama.cpp's named chat templates `mistral-v7` and `mistral-v7-tekken` (what its
  converter writes for Mistral Small 3.0 and 3.1 and Devstral Small 2505) expand to Jinja at load,
  from `tokenizer.chat_template` or `LocalModelConfig::chat_template`, and render as llama.cpp's
  `llm_chat_apply_template` does (system message in place, no BOS, no generation prompt, tools
  ignored). Any other bare name is a load error that lists the supported ones.
- `provider-local`: the model file's sampling defaults apply. The GGUF keys `general.sampling.temp`,
  `general.sampling.top_k` and `general.sampling.top_p` are read at load, and the converter writes
  them from `generation_config.json`. Each value resolves from the request, then `SamplingConfig`,
  then the file, then the built-in default, and `LocalModel::sampling()` reports the result.
  Breaking: `SamplingConfig::temperature`, `top_k` and `top_p` are `Option` (`None` defers to the
  file), and the built-in values are the constants `SamplingConfig::DEFAULT_TEMPERATURE` (1.0),
  `DEFAULT_TOP_K` (64) and `DEFAULT_TOP_P` (0.95).
- `provider-local`: the Mistral Small 4 EAGLE drafter (`mistralai/Mistral-Small-4-119B-2603-eagle`,
  architecture `mistral4-eagle`) as `DrafterSource::File` with a checkpoint source
  (`mistralai/Mistral-Small-4-119B-2603-eagle:<revision>`). The converter turns its Mistral-format
  files (`params.json`, FP8 `consolidated.safetensors`) into a GGUF at `convert.quant`; the drafter
  is two latent attention layers over a dense FFN that use the target's embedding and LM head, with
  a K/V cache of its own. It pairs with a `mistral4` target on the CPU only and serves one sequence
  at a time.
- `provider-local`: a DFlash block drafter as `DrafterSource::File`: the preset
  `muse-glimmer-30b-dflash-q4_0` (llama.cpp's `dflash-Muse-Glimmer-30B-Q4_0.gguf`), another `dflash`
  GGUF, or a checkpoint such as `meta-models/Muse-Glimmer-30B-assistant` converted at
  `convert.quant`. It proposes up to 15 tokens per round in one pass from the target's hidden
  features at five layers, keeps a sliding window K/V ring of its own, and runs on the CPU only with
  one sequence at a time.
- `provider-local`: preset `r1-distill-llama-8b-q4_0` (`unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF`,
  Q4_0, `llama` architecture).

### Changed

- `provider-local`: the K/V cache is paged. Blocks of 16 positions live in per layer group pools,
  and a prefix store names full blocks by a hash chain over their token ids, so a finished
  request's blocks stay cached (least recently used evicted first) and an unrelated request does
  not evict a prefix. A hybrid model (Qwen 3.5) resumes only from a block boundary that has a
  recurrent state snapshot, taken below the last end of turn token of each prompt. Breaking:
  `prompt_cache_usage.read_tokens` is a multiple of 16 (the trailing partial block, at most 15
  tokens, is recomputed); the pool of a full attention layer group holds twice `context_length`
  positions, so `LocalModel::kv_cache_bytes` grows (Gemma 4 E2B at 8192: 481 MB); and CPU attention
  sums in a different order than candle's matmul attention, so a greedy reply can differ from 0.6.2
  where two logits are close.
- `provider-local`: continuous batching. The engine is a step scheduler: up to
  `BatchingConfig::max_sequences` requests (default 4) run at once, every step is one forward pass
  over a decode row per running sequence plus prompt chunks within `max_step_tokens` rows, and all
  sequences share one K/V block pool (`kv_tokens`, default twice `context_length`, so more
  sequences do not grow it). A request that needs a block when the pool is full preempts the
  youngest running one, which resumes from the prefix store, and a slow consumer stalls only its own
  request. `BatchingConfig` parses from `seqs=4,kv=16384,step=256,prefix=off`
  (`CUCA_LOCAL_BATCHING` in `examples/local_model.rs`) and `LocalModel::serving_stats` reports the
  scheduler; a request speculates only while it runs alone, and an in-trunk, EAGLE or DFlash drafter
  limits the engine to one sequence. On the CPU a sequence's output equals what it produces alone,
  bit for bit.
- `provider-local`: `LocalModelConfig` has the new public fields `chat_template`, `convert`,
  `batching`, `shards` and `gpu_layers`, and the crate root exports `BatchingConfig`,
  `ConvertConfig`, `ModelPart`, `ModelTemplate`, `PresetPart`, `PresetTemplate`, `ServingStats` and
  `WeightQuant`. Breaking: code that builds `LocalModelConfig` with a struct literal, without
  `..Default::default()`, must set the new fields.
- `provider-local`: `rope.scaling.yarn_log_multiplier` sets the YaRN cos/sin magnitude for every
  architecture, as llama.cpp does (`get_mscale(f, 1) / get_mscale(f, m)`); a file without the key
  keeps ggml's `1 + 0.1 ln f` boost. A `llama` file that carries the key (Devstral 2 123B) gets a
  different magnitude, so its logits change.
- `provider-local`: the batched CPU quantized matmul (`model/qmm.rs`) serves Q4_0, Q4_1, Q5_0, Q5_1
  and Q8_0 weights, and a row's result is bit-identical alone or in any batch. Q4_1, Q5_0 and Q5_1
  run 2 to 4 times faster than candle's per row kernel from 4 rows on (measured on a Ryzen 9
  9950X3D2). K-quants and every other dtype stay on candle's per row kernel, which is also row
  independent.
- `provider-local-gpu`: dense weights (attention projections, dense FFNs, the LM head) are
  multiplied by two CubeCL kernels of this crate: a matrix-vector kernel with f32 accumulation for
  up to 64 input rows (decode, batched decode, verification, prompt tails) and a dequantizing slice
  kernel that feeds burn's float matmul on longer prefill chunks. Q4_0, Q4_1 and Q8_0 weights are
  held as they are and other quantized dtypes are requantized to Q8_0; burn's quantized matmul is
  not used. A weight larger than 256 MiB on the device is split into row chunks.
- `provider-local`: checkpoint conversion encodes `q4_0`, `q8_0` and `f16` tensors on every core and
  reads the next block while the current one is written, with identical output bytes.
- `provider-local`: the `olmoe-1b-7b-q4_0` preset pins `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`
  (Q4_0, revision `2ac1d273`). Breaking: it downloads a different file than 0.6.2's 0924
  `bartowski` one, so replies can change.

### Removed

Models first released before 2025 and the engine code only they needed.

- `provider-local` presets `gemma2-2b-q4_0`, `qwen2.5-0.5b-q8_0`, `llama3.2-1b-q4_0`,
  `phi3.5-mini-q4_0`, `smollm2-360m-q8_0`, `tinyllama-1.1b-q4_0` and `granite3.1-moe-1b-q4_0` (all
  first released between December 2023 and December 2024). Any GGUF of those models still loads
  when its architecture is supported (`llama`, `qwen2`, `phi3`).
- The `gemma2` and `granitemoe` architectures: a GGUF with that `general.architecture` fails with
  the unknown architecture error, and the checkpoint classes `Gemma2ForCausalLM` and
  `GraniteMoeForCausalLM` fail with the no converter error, both naming the value. The Granite MoE
  `block_sparse_moe` expert tensors leave the converter with them.
- Attention logit soft-capping (the `{arch}.attn_logit_softcapping` key): only Gemma 2 used it. The
  final logit soft-cap of Gemma 4 stays.
- The Llama 3 tool call syntax (`ToolSyntax::LlamaJson`: a bare `{"name": ..., "parameters": ...}`
  reply and the `<|python_tag|>` body that became a `python` call); only Llama 3.2 used it. A model
  with such a template answers in plain text. The tagged JSON syntax still reads `parameters` as an
  alias of `arguments`.
- The pre-tokenizer names `smollm`, `megrez`, `stablelm2`, `phi-2`, `mpt`, `jais`, `jina-es`,
  `jina-de`, `jina-v2-es`, `jina-v2-de`, `codeshell` and `minerva-7b`, whose families were first
  released before 2025. `unsupported pre-tokenizer` names them.
- The converter's Phi 3 SentencePiece vocabulary reader (a Phi 3 or 3.5 SentencePiece checkpoint
  fails with `CucaError::Config`; Phi 4 mini, which has a GPT2 tokenizer, converts), its SmolLM
  `add_bos_token` override and the tokenizer's special token `lstrip` and `rstrip` rule, which only
  Phi 3 SentencePiece files used.

### Fixed

- `provider-local`: a speculative round whose accepted draft ends the reply (end of generation, a
  stop string or the token budget) does not cache that draft. The accepted drafts are emitted like
  sampled tokens before the round is cached, so the K/V rows, the cached ids and the published
  prefix blocks end where plain decoding's do.

## 0.6.2

### Changed

- `provider-local` (GPU): mixture-of-experts layers (qwen3moe, olmoe,
  granitemoe, qwen35moe) run in fused CubeCL kernels instead of one burn
  matmul triple per selected expert (`moe_kernel.rs`, safe Rust, attached
  through burn's `backend_extension`; new direct dependencies `cubecl` and
  `burn-cubecl`, burn features `extension` and `cubecl`). Routing (softmax
  and top-k) runs on the device and a resident layer never reads it back,
  so a resident MoE token has no per-layer host wait; a tiered layer reads
  back only the router output and loads missing experts into a device slot
  pool, computing in groups that do not change a bit of the result. Q4_1
  experts are read as Q4_1 (the 5 Q4_1 down layers of Qwen3.6-35B-A3B were
  held as f32, 4.2 MB per expert); `plan_dense` no longer sees expert
  tensors. On a RX 9070 XT, against the previous commit: OLMoE resident
  ~15 -> ~44 tok/s, Qwen3.6-35B-A3B at `tiered:device=4g,ram=12g` 3.7/4.5 ->
  6.5/8.3 tok/s cold/warm (a long reply 5.9 -> 10.1), at `device=6g,ram=12g`
  5.3 -> 9.6, Qwen3-30B-A3B at `device=6g,ram=12g` 2.7/2.9 -> 4.9/6.1. A
  tiered load now agrees with the resident one to float rounding instead of
  bit for bit on a GPU (tiered placements still agree among themselves bit
  for bit).

- `provider-local` (GPU): faster decode of mixture-of-experts and hybrid
  models. The gated delta-net step queues about half the operations (one
  product-and-sum convolution for a single token, one normalisation of the
  query and key heads, value heads broadcasting their key head instead of a
  repeat, `ssm_beta` and `ssm_alpha` as one f32 matmul), a single token sums
  its experts' outputs without a zero tensor, and an expert uploaded from the
  RAM tier shares the tier's bytes instead of copying them. On a RX 9070 XT,
  Qwen3.6-35B-A3B at `tiered:device=4g,ram=12g` went from 2.9 cold / 3.3 warm
  to 3.7 / 4.5 tok/s (a long reply at `device=6g,ram=12g`: 4.6-4.8 to 5.3),
  Qwen3-30B-A3B at `device=6g,ram=12g` from 2.3 / 2.5 to 2.7 / 2.9. Decode is
  bound by the host: one readback of the router logits per layer costs about
  1 ms however little it carries. Output is unchanged up to float rounding.

### Added

- `provider-local`: architecture `qwen35moe` (Qwen3.6-35B-A3B): the `qwen35`
  hybrid stack with a mixture of experts in every layer (softmax router,
  renormalised top-k) plus a shared expert scaled by a sigmoid gate. It runs
  on the CPU and on a GPU, with resident or tiered experts; the prediction block in the file
  is ignored, and `DrafterSource::InTrunk` on it fails with
  `CucaError::Config`. Preset `qwen3.6-35b-a3b-q4_0`.
- `provider-local-gpu`: gated delta-net (hybrid `qwen35` and `qwen35moe`)
  layers, gated attention and the shared expert run on the GPU. The
  recurrent state is kept on the device with a free checkpoint and the CPU's
  `truncate_cache` fallback (no verify record). The `qwen35` GPU load error
  is gone.

### Fixed

- `provider-local`: gated delta-net layers with fewer key heads than value
  heads (`ssm.group_count` < `ssm.time_step_rank`) read key head `h %
  group_count` for value head `h`, the tiled order llama.cpp's converter
  writes; they used the HuggingFace grouped order before. Qwen3.5 0.8B has
  equal head counts and is unaffected.
- `provider-local-gpu`: `plan_dense` weighs every expert of a stacked expert
  tensor, so a MoE model whose Q8 weights outweigh one expert of each Q4
  tensor converts those Q8 weights to f32 instead of its Q4 experts (the
  Qwen3.6-35B-A3B experts would have cost 7 times the device memory).

## 0.6.1

### Added

- `provider-local`: tiered expert placement for mixture-of-experts models
  (`LocalModelConfig::experts`, `ExpertPlacement::{Resident, Tiered}`,
  `ExpertTiers`). Routed experts stay in the GGUF file and load on demand
  through bounded RAM and (on a GPU) device caches with learned heat; output
  equals the resident mode on the same device. `LocalModel::expert_tier_stats`
  and `LocalModel::expert_heat` (`ExpertTierStats`, `ExpertHeat`, reusable via
  `ExpertTiers::warm_from`).
- `provider-local`: architectures `qwen3moe` and `olmoe`, presets
  `qwen3-30b-a3b-q4_0` and `olmoe-1b-7b-q4_0`.

### Fixed

- GPU: an expert with one row in a multi-row pass no longer loses the Vulkan
  device; dropping a GPU model returns its device memory to the driver.
- CI: the test job builds without debug info so it fits the runner's disk.

## 0.6.0

### Added

- `service-scheduler` feature (owns `tokio` and `tracing`): a per-backend call
  scheduler and a dispatcher over several backends, in
  `services::scheduler`. It is an explicit-call service, so it never
  implements `CucaPlugin`.
- `Scheduler`, `SchedulerConfig`, `SchedulerError`: a priority queue per
  backend with aging (a waiting call gains one point per completed call),
  `Priority` (`Low`, `Medium`, `High`, `Urgent`), a reserved `Lane` served
  first from a configurable running level, `max_waiting` refusal with
  `SchedulerError::QueueFull`, and `SchedulerSnapshot` with running, waiting
  and recent calls, buckets and per-kind totals (at most 32 kinds, the rest
  counted as `"other"`).
- Adaptive parallelism tuner per backend, reported by `TunerSnapshot`,
  `TunerPhase`, `LevelChange`, `ChangeReason`, `Direction` and `Metric`.
- `CallMeta`, `CallSlot`, `CallReport`, `CallOutcome`: the call description
  and the slot a caller must finish.
- `DispatchGate` and `OpenGate`: a caller-owned pause and stale-task check
  shared by every queue. `Clock` and `SystemClock` make time injectable.
- `Dispatcher`, `DispatcherConfig`, `DispatchError`, `Completion`:
  least-load placement over `BackendRegistry` backends, failover when a
  backend is unreachable, a circuit breaker with an unreachable cooldown,
  periodic `rebalance` of waiting calls, `set_backends` to swap the list, and
  a per-call timeout.
- `BackendSpec`, `BackendClient`, `ClientFactory`, `Backend`: a backend holds
  a ready `CucaClient` or a factory that builds it once before the first
  slot is reserved, with an optional model tag and thinking override.
- `tracing` debug spans `scheduler.wait` and `scheduler.stream` under the
  target `cuca::scheduler`.
- `examples/scheduler.rs`, `tests/service_scheduler.rs` and the Scheduler
  page of the documentation site.

### Changed

- Local provider: a speculative round always verifies its first draft and
  adds each further one only while the drafter's calibrated confidence makes
  it pay for its measured verification cost. `LocalModelConfig::draft_tokens`
  is now the cap, default 5 (was 3). A seeded sampling run still drafts the
  full cap.
- Local provider: sliding-window layers hold at most `window - 1 + 1280`
  positions (CPU and GPU) and are compacted before they overflow; a
  truncation below a compacted layer's floor empties the cache.
  `LocalModel::kv_cache_bytes` reports the bounded size (Gemma 4 E2B at 8192
  positions: 145 MB, was 302 MB).
- Local provider: row-exact attention runs on candle's worker pool instead
  of spawning threads per call, and `top_k = 0` sampling no longer sorts the
  vocabulary.

## 0.5.2

### Changed

- Rust best-practices and performance review round: fewer clones and allocations in providers, the local engine, plugins and services.
- Prompt-cache LRU eviction is now O(log n).
- Lint suppressions moved to `#[expect]` with cleanups.

## 0.5.1

### Breaking

- `LocalModelConfig` has three new fields: `device: LocalDevice` (default
  `LocalDevice::Cpu`), `drafter: Option<DrafterSource>` (default `None`) and
  `draft_tokens: usize` (default 3). Code that builds `LocalModelConfig` with
  an exhaustive struct literal, without `..Default::default()`, must set them.
- `LocalModelConfig::context_length` is now `Option<usize>` (default `None`),
  not `usize`: `None` resolves to the smaller of 8192 and the model's own maximum,
  so models trained on fewer positions (OLMo 2, TinyLlama) load without
  configuration. Wrap an explicit value in `Some(..)`; an explicit value above the
  model's maximum still fails to load.
- `provider-local` is no longer Gemma-only, and its model selection API moved
  from Gemma-specific constructors to a preset table. Removed: `Gemma4Variant`,
  `Gemma4Quant`, `ModelSource::gemma4_it`, `gemma4_e2b_it`, `gemma4_e4b_it`,
  `gemma4_e2b_it_q4_0` and `ModelSource::PRESET_NAMES`. Use
  `ModelSource::PRESETS` (a slice of `ModelPreset`), `ModelSource::preset(name)`,
  `ModelPreset::source()`, `ModelSource::default_model()` (Gemma 4 E2B Q4_0, the
  `LocalModelConfig` default), or parse a name:
  `"gemma4-e4b-q4_0".parse::<ModelSource>()?`. The four Gemma 4 preset names are
  unchanged.
- The example `local_gemma` is now `local_model`
  (`cargo run --example local_model --features provider-local`;
  `examples/local_gemma.rs` is `examples/local_model.rs`).
- A GGUF whose architecture is not in the supported table, or whose
  `tokenizer.ggml.model` or `tokenizer.ggml.pre` the engine does not implement,
  still fails to load, but the error now names the value and lists what is
  supported. A mixture-of-experts checkpoint no longer fails by itself: the
  `granitemoe` architecture runs.

### Added

- `provider-local` is a generic GGUF engine, as llama.cpp's loader is:
  `general.architecture` selects the behaviour from one table, and every
  dimension still comes from the file. Supported: `gemma4`, `gemma3`, `gemma2`,
  `llama`, `qwen2`, `qwen3`, `phi3` (Phi 3.5 and 4-mini), `smollm3`, `granite`,
  `granitemoe` (a top-k mixture of experts), `olmo2`, `ernie4_5` and `qwen35`, plus
  the `gemma4-assistant` drafter. The forward
  pass gained per-layer head counts, fused QKV and gate/up projections, QKV
  biases, QK-norm, post-norms, sliding-window patterns, NORM and NEOX RoPE with
  partial rotary dimensions, linear, YaRN and LongRoPE scaling, NoPE layers,
  embedding, residual and logit scales, and expert routing, on the CPU and on
  every GPU backend. Qwen 3.5 (`qwen35`: gated delta-net layers with a
  recurrent state plus gated full attention, and an optional embedded
  multi-token-prediction block) runs on the CPU and is rejected on a GPU device
  with an error naming the cause; its recurrent state is checkpointed while
  prefilling (one checkpoint slot, about 61 MB with the verification copies for
  the 0.8B model) so prefix reuse and speculative-verification rollback stay
  exact, and its reference arithmetic matches HuggingFace within 5e-5 on the logits.
- Qwen 3.5 writes tool calls in the XML style
  (`<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`);
  the output parser detects it from the template and reads each value as JSON when
  it is valid JSON and as a string otherwise.
- Tokenizers, in Rust and built from the GGUF: SentencePiece (`llama`),
  byte-level BPE (`gpt2`) with hand-written linear pre-tokenizers for the
  `tokenizer.ggml.pre` values of the Llama 3, Qwen, SmolLM, GPT-2, StarCoder,
  GPT-4o and DeepSeek families (a new dependency of `provider-local`:
  `unicode-general-category`, pure Rust), and Gemma 4's space-escaped scheme.
  Special tokens are cut out of the text as llama.cpp does, BOS/EOS follow the
  model's flags without doubling, and Phi-3-family `rstrip` is honoured. On the
  catalog models the token ids equal the reference tokenizers'.
- Chat templates render the GGUF's own Jinja text with no model-specific code:
  Python string methods, `raise_exception`, `strftime_now`, a `tojson` and a
  `string` filter with Python's formatting, `{% generation %}` tags, and a
  `tools` variable that exists only when the request declares tools.
- Tool declarations reach the template in OpenAI key order (`type`, then `function`
  with `name`, `description`, `parameters`) and `tojson` keeps key order, so the
  tool block of a prompt equals what Python renders; the order inside a tool's JSON
  schema is that of the request's `serde_json` map (sorted unless `preserve_order`).
- Reasoning and tool calls follow the model's template: reasoning blocks
  (`<|channel>thought`, `<think>`) become `Thinking` blocks and `reasoning_tokens`
  counts them; tool calls are parsed from Gemma 4's custom syntax, tagged JSON
  (Qwen, SmolLM, Granite), or bare JSON and `<|python_tag|>` (Llama 3.x), and the
  end-of-generation ids come from the metadata and the vocabulary. Markers are
  matched on text, so multi-token spellings work.
- Gemma 2 (attention and final logit soft-caps, alternating sliding window), OLMo 2
  (no pre-norms, full-width Q/K norm), dense Granite and ERNIE 4.5 run through the
  same architecture table as the others, on the CPU and on every GPU backend; on
  the six models checked against HuggingFace (Gemma 2 2B, OLMo 2 1B, Granite 3.3
  2B, ERNIE 4.5 0.3B, SmolLM 2 360M, TinyLlama 1.1B) the reference arithmetic
  matches exactly. ERNIE has no preset: the GGUFs that exist omit
  `tokenizer.ggml.add_space_prefix`, which changes its answers (see the docs).
  Chat templates that read the `thinking` variable (Granite 3.3) now report
  switchable reasoning and receive it from the request.
- A verified preset table, `ModelSource::PRESETS` (`ModelPreset`): Gemma 4 E2B and
  E4B, Gemma 2 2B, Gemma 3 270M and 1B, Qwen 3 0.6B and 1.7B, Qwen 2.5 0.5B,
  DeepSeek-R1-Distill-Qwen 1.5B, Qwen 3.5 0.8B, Llama 3.2 1B, TinyLlama 1.1B, SmolLM 2 360M and
  SmolLM 3 3B, Phi 3.5 mini, Phi 4 mini (two quantizations), OLMo 2 1B, Granite
  3.3 2B and Granite 3.1 MoE 1B, each pinned to a commit and a SHA-256, named
  `family-size-quant`. `LocalModel::kv_cache_bytes` reports the cache size, and `LocalModel::capabilities`
  returns `LocalCapabilities { reasoning, can_disable_thinking, tools }` read from
  the model's template and output conventions.
- An opt-in multi-token-prediction drafter for self-speculative decoding:
  `LocalModelConfig::drafter` (an `Option<DrafterSource>`: `File(ModelSource)`, such
  as the `gemma4-e2b-mtp-f16` preset for a Gemma 4 E2B target, or `InTrunk`, the
  head embedded in a Qwen 3.5 `*-MTP` file, CPU only; a `ModelSource` converts with
  `.into()`), `draft_tokens`, and `LocalModel::draft_stats` returning `DraftStats`
  (with `acceptance_rate`). Greedy output equals plain decoding
  (`tests/provider_local_mtp.rs` checks it; `examples/local_model.rs` reads
  `CUCA_LOCAL_DRAFTER`, a preset or `in-trunk`, and `CUCA_LOCAL_DRAFTER_PATH`).
  Measured on the CPU at three drafts per round: Qwen 3.5 0.8B Q8_0 with its
  in-trunk head 1.62x on code (72 % of the drafted tokens accepted), 1.18x on a list
  and 0.98x on prose; the Gemma 4 file drafter 1.17x, 1.37x and 1.00x on the same
  three kinds of text.
- On Vulkan, files that mix quantization schemes (Llama 3.2 and Phi 3.5 are Q4_0
  files with Q4_1 layers and a Q6_K head) no longer fail at a matmul launch: the
  loader holds the weights of the scheme with fewer bytes as exact f32 where burn's
  autotune could replay one scheme's kernel on the other, a few hundred MB more
  device memory on such files.
- `tests/provider_local.rs` is a multi-model matrix selected by `CUCA_LOCAL_MODEL`
  or `CUCA_LOCAL_MODEL_PATH`: what runs follows the loaded model's template, with
  exact usage counts, thinking on and off, tool round trips, a long-context
  needle and prefix reuse. `CUCA_LOCAL_REF_DIR` adds a prompt-token check against
  HuggingFace oracle dumps. The docs have a new page, "Local models and
  formats", with the preset catalog, measured K/V cost and the limits found.
- `provider-local` runs on a GPU through burn 0.22 / CubeCL. Five new cargo
  features: `provider-local-gpu` (the shared GPU engine; it selects no backend
  alone) and `provider-local-vulkan`, `provider-local-metal`,
  `provider-local-cuda` and `provider-local-rocm`, each of which enables
  `provider-local-gpu` plus the matching burn backend. The graphics backends
  (wgpu: SPIR-V for Vulkan, MSL for Metal) are Rust, but every GPU feature
  compiles C: CubeCL's runtime pulls an embedded store (`turso`) that builds C
  through `cc`, and on Windows a dependency's build script runs the SDK
  resource compiler (`rc.exe`; `windres` on the GNU target). Metal runs on
  Apple only but compiles everywhere.
  CUDA and ROCm pull cubecl's LLVM backend: its build script downloads a
  prebuilt LLVM on the first build (network needed once, cached) and links it
  statically, and ROCm is Linux-only. The CPU path is unchanged (candle 0.11,
  same API and throughput), and nothing selects a GPU automatically.
- `LocalDevice` (`Cpu` default, `Vulkan(GpuAdapter)`, `Metal(GpuAdapter)`,
  `Cuda(usize)`, `Rocm(usize)`) and `GpuAdapter` (`Default`,
  `Discrete(usize)`, `Integrated(usize)`), re-exported from the crate root
  under `provider-local`. `LocalDevice::required_feature` names the cargo
  feature a device needs, and `LocalDevice` parses from `cpu`, `vulkan`,
  `vulkan:<n>`, `vulkan:integrated:<n>`, the same three forms for `metal`, and
  `cuda`, `cuda:<n>`, `rocm`, `rocm:<n>` (ASCII case-insensitive). Select one
  with `LocalModelConfig::device`. Every variant exists in every build:
  selecting a GPU whose feature is off fails `LocalModel::load` with a
  `CucaError::Config` before any thread starts.
- A GPU that cannot be opened (no adapter, missing driver) fails
  `LocalModel::load` with a `CucaError::Provider`. The engine thread now
  catches a panic during load and reports it as
  `local engine failed to initialize: <message>` instead of the opaque
  "local engine thread exited during load".
- GPU weight dtypes: Q4_0 and Q8_0 matmul weights are repacked at load into
  burn's block-quantized layout and stay quantized in device memory; F32, F16 and
  BF16 weights are uploaded as f32. Any other dtype (Q4_1, Q5_x, Q8_1 and the K-quants)
  is dequantized at load and requantized to Q8_0, costing about its file size or
  less on the device, with a rounding error of at most half a Q8_0 step per
  element. Device memory
  is about the file size minus the per-layer embedding table of Gemma 4 (still
  read from the file per token on the host), plus the K/V cache at the CPU
  formula.
- GPU activations stay in f32, while candle's CPU quantized matmul rounds
  activations to Q8_0, so GPU and CPU logits differ slightly; the greedy
  outputs of the live suite are identical. On Windows with an AMD RX 9070 XT
  over Vulkan, the live `tests/provider_local.rs` matrix passes for Gemma 4 E2B
  Q4_0, Llama 3.2 1B, Phi 3.5 mini, Gemma 2 2B, OLMo 2 1B and Granite 3.3 2B. Metal,
  CUDA and ROCm are compile-checked only.
- `CUCA_LOCAL_DEVICE` (`LocalDevice` syntax) is read by `tests/provider_local.rs`
  and `examples/local_model.rs`, not by the library, to set
  `LocalModelConfig::device`; the example prints the device it loaded on. The
  GPU parity unit tests (`gpu_matches_cpu_*`, `gpu_drafter_matches_cpu_drafter`)
  run only when it names a GPU.
- docs.rs and CI feature lists: `[package.metadata.docs.rs]` lists every feature
  explicitly instead of `all-features`, omitting `provider-local-cuda` and
  `provider-local-rocm` (docs.rs builds have no network for the LLVM download).
  CI uses the same list (`ALL_NO_LLVM`) in place of `--all-features` for
  clippy, test and doc, and a new job, `local_gpu_llvm`, checks the CUDA and
  ROCm features on Linux.

## 0.5.0

### Breaking

- `ProviderEndpoint` has a new variant, `Local`. An exhaustive `match` on
  `ProviderEndpoint` must add an arm for it.

### Added

- `provider-local`: Gemma 4 (E2B and E4B, Q4_0 or Q8_0 presets; any dense
  `gemma4` GGUF loads) runs in-process on the CPU through
  candle 0.11, with no HTTP endpoint and no llama.cpp. The engine code is pure
  Rust with no FFI written by cuca; candle's dependency tree builds one C crate
  (`onig_sys`, via `tokenizers`), so a C compiler is required.
  `LocalModel::load(LocalModelConfig)` downloads the pinned model into a cache
  directory (resumable, SHA-256-verified) or opens a GGUF file; attach it with
  `CucaClientBuilder::with_local_model` and select `ProviderEndpoint::Local`.
  New public items: `LocalModel`, `LocalModelConfig`, `ModelSource`,
  `Gemma4Variant`, `Gemma4Quant`, `SamplingConfig`, `DownloadProgress`,
  `DownloadProgressCallback`, `CucaClient::local_model`. The engine is a single
  slot with a bounded queue, reuses the K/V cache across requests that share a
  prefix, is text-only, and reports exact token usage. See
  `examples/local_gemma.rs` and `tests/provider_local.rs`; build with
  `RUSTFLAGS="-C target-cpu=native"` for candle's SIMD kernels.
- `provider-local` model selection: `ModelSource::gemma4_it(variant, quant)`,
  `gemma4_e2b_it(quant)` and `gemma4_e4b_it(quant)` build verified presets
  (`ggml-org` repositories, pinned commit and SHA-256), `gemma4_e2b_it_q4_0()`
  stays the default, `ModelSource::hugging_face(repo, revision, file)` names any
  other file, and `ModelSource` parses from a preset name
  (`ModelSource::PRESET_NAMES`) or `repo:revision:file`. The loader derives
  every dimension from the GGUF metadata and tensor shapes, supports
  grouped-query attention (E4B has two KV heads), and reads the per-layer and
  token embedding rows in F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and the
  K-quants. MoE, per-layer KV head counts, differing key and value lengths and
  IQ-family quantizations fail to load with a `CucaError::Provider`. The K/V
  cache costs `context_length * 2 * 4 * sum(n_kv_head * head_dim)` bytes over
  the K/V-owning layers (302 MB at 8192 for E2B, 939 MB for E4B). The live
  tests and the example read `CUCA_LOCAL_MODEL` (preset name or
  `repo:revision:file`) next to `CUCA_LOCAL_MODEL_PATH`.

## 0.4.0

### Breaking

- `UnifiedResponse` has a new public field, `usage: Option<TokenUsage>`. Code
  that builds a `UnifiedResponse` with a struct literal must add `usage: None`.
  The field is `#[serde(default)]`, so serialized 0.3 responses still
  deserialize.
- `UnifiedResponse::completion_tokens` and `prompt_tokens` change meaning on
  the OpenAI-compatible adapters (OpenAI, DeepSeek, vLLM, LM Studio and the
  llama.cpp chat route). When the server reports usage, they are the provider's
  own token counts: `completion_tokens` is no longer one per `Text`, `Thinking`
  or `ToolCall` block, and `prompt_tokens` is no longer `0`. Without a
  reported usage, and on Gemini, Anthropic, the llama.cpp native `/completion`
  route and the speculative orchestrator, the block-count fallback stays and
  `usage` is `None`. `plugin-telemetry` and `plugin-session-log` now record the
  real counts; `CostPlugin` still uses its tiktoken estimates.

### Added

- Every OpenAI-compatible request body carries
  `"stream_options": {"include_usage": true}`, and `ChatCompletionTranslator`
  reads `usage` (including `completion_tokens_details.reasoning_tokens`) from
  whichever frame carries it. `ChatCompletionTranslator::take_usage` exposes
  it.
- `TokenUsage { prompt_tokens, completion_tokens, reasoning_tokens }`,
  exported from the crate root.
- `CucaClient::generate_stream_with_response` returns the block stream plus a
  `ResponseHandle`; `ResponseHandle::take` yields the call's terminal
  `UnifiedResponse` once the stream has ended. Unlike a plugin's
  `on_response_complete`, the handle belongs to one call, so concurrent calls
  stay apart.
- `UnifiedRequest::tools` reaches the wire in every provider adapter
  (OpenAI-compatible `tools`, Anthropic `tools`, Gemini
  `functionDeclarations`), without a tool-choice override.

### Fixed

- `ChatCompletionTranslator` no longer flushes a tool call on a
  `"finish_reason": null` frame, which emitted calls with `null` arguments.
- A usage frame that also drains a flushed tool call still records its usage.
