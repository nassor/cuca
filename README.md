# CUCA

**Compact Universal Client for Agents**

> Legendary vigilant witch; small footprint that constantly watches for responses.

[![Website](https://img.shields.io/badge/docs-nassor.github.io%2Fcuca-2f81f7)](https://nassor.github.io/cuca/)
[![Crates.io](https://img.shields.io/crates/v/cuca.svg)](https://crates.io/crates/cuca)
[![CI](https://github.com/nassor/cuca/actions/workflows/ci.yml/badge.svg)](https://github.com/nassor/cuca/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.100%2B-orange)](https://www.rust-lang.org)

CUCA is a Rust crate for language models, used in two ways:

- A client for LLM APIs. One request type and one stream of typed replies work with OpenAI, Anthropic, Gemini, DeepSeek, llama.cpp, vLLM and LM Studio.
- A local engine, `provider-local`, that runs the model itself on your CPU, your GPU or both, and spreads a model larger than either memory over VRAM, RAM and the SSD. It runs in three modes: as a library inside your program, as an OpenAI-compatible server, and as a load balancer over several servers. `cuca run` starts the server, the balancer or both, as its configuration file says.

<img src="docs/static/overview.svg" alt="Your application sends requests either over HTTP to an LLM API, or to the local engine in its own process. HTTP clients reach the same engine through a balancer and a model server." width="660">

Nothing compiles by default: you pick Cargo features, and the build fails until at least one provider is on. The [features page](https://nassor.github.io/cuca/reference/features/) lists them all.

## Client for LLM APIs

<img src="docs/static/mode-client.svg" alt="Your app's request passes the plugins' on_request hooks and the provider adapter, goes over HTTP to the LLM API, and comes back as server-sent events that the SSE parser turns into typed blocks, which pass the plugins' on_stream_chunk hooks on the way to your app." width="660">

You build a `UnifiedRequest`, and `CucaClient::generate_stream` returns a stream of `MessageContentBlock` values (`Text`, `Thinking`, `ToolCall` and others), whichever provider answers. The SSE parser reuses one buffer and copies a frame only when it emits an event. The [Quick start](#quick-start) streams a first reply.

- [Providers](https://nassor.github.io/cuca/providers/): `provider-openai` (also Ollama and any OpenAI-compatible server), `provider-anthropic`, `provider-deepseek`, `provider-gemini`, `provider-llamacpp`, `provider-vllm` and `provider-lmstudio`.
- [Plugins](https://nassor.github.io/cuca/plugins/) watch the request and the stream: MCP, WASM sandbox, memory, guardrails, subagents, human approval, web search, skills, telemetry, session log, cost accounting and redaction.
- [Services](https://nassor.github.io/cuca/services/) are called directly: prompt cache, entity extraction, session replay, speculative fast/slow routing, rate limiting, a vector store, a call scheduler and evals for applications built on cuca ([Evaluations](https://nassor.github.io/cuca/evals/) covers the method and the `cuca eval` command).
- The request carries one thinking effort, `minimal` to `xhigh`, mapped onto each provider's reasoning control and ignored by providers without one. It also carries the sampling fields `temperature`, `max_tokens`, `top_p`, `top_k`, `seed` and `stop`; a field the backend has no equivalent for returns `CucaError::Config`.

## Local engine

`provider-local` runs a GGUF model in Rust, with no llama.cpp and no FFI written by cuca: candle on the CPU, burn and CubeCL on a GPU through the `provider-local-vulkan`, `-metal`, `-cuda` or `-rocm` feature. It reads the architecture from the file and supports 21, among them Gemma 4, Qwen 3.5, Qwen 4, Mistral Small 4 and DeepSeek-V4.1. A preset name downloads a pinned file, and a Hugging Face safetensors checkpoint is converted once to a cached GGUF. The `provider-local` feature is the core (a GGUF file on the CPU, 17 of the 21 architectures as main models, no C build; the drafter architectures need `provider-local-drafters`); `provider-local-download`, `-convert`, `-drafters`, `-distributed`, `-deepseek41` and `-qwen4` add downloads, checkpoint conversion, speculative decoding, layer stages, DeepSeek-V4.1 and Qwen4, and `provider-local-full` turns on all of them. See [Choose a model](https://nassor.github.io/cuca/local/models/) and [Model files and downloads](https://nassor.github.io/cuca/local/model-sources/).

### VRAM, RAM and SSD

<img src="docs/static/hybrid-placement.svg" alt="The GPU computes from VRAM and the CPU from RAM, while the GGUF file stays on the SSD. VRAM holds the last gpu_layers layers, attention, the router, the head and the expert device tier; RAM holds the first layers, the embeddings, host experts, the expert RAM tier and the Engram row cache; reader threads fill RAM from the file and uploads fill VRAM from RAM." width="660">

A model does not have to fit one memory. The GGUF file stays on the SSD, and four keys choose which parts move into RAM or VRAM, and whether the CPU or the GPU computes them:

- `gpu_layers` runs the last layers on the GPU and the first ones on the CPU, as llama.cpp's `-ngl` does.
- `experts { host; }` keeps a mixture of experts' routed experts in RAM for the CPU, while attention, the router and the head run on the GPU.
- `experts { tiered ... }` leaves the experts in the file and caches the hottest ones in RAM (`ram_bytes`) and VRAM (`device_bytes`). Output equals a resident load's, bit for bit on the CPU and to float rounding on a GPU.
- `engram` bounds the RAM cache of DeepSeek-V4.1's Engram table, which also stays in the file.

Qwen3.6-35B-A3B is a 20.84 GB file; on a 16 GB GPU it runs with 4 GiB of experts in VRAM, 12 GiB in RAM and the rest read from the SSD on demand. Save this as `moe.kdl` and run it from the repository root; the command runs the same on Linux, macOS and Windows (PowerShell):

```kdl
source "qwen3.6-35b-a3b-q4_0"
device "vulkan"
experts { tiered device_bytes="4g" ram_bytes="12g"; }
```

```
cargo run --release --example local_model --features provider-local-vulkan,provider-local-download -- --config moe.kdl
```

The same keys go in a `model` node of the server's `serve` section, and in library mode they are the fields of `LocalModelConfig`. On an RX 9070 XT (16 GB) with 125 GB of RAM, Muse Glimmer 30B (16.27 GB) decodes at 8.3 tokens/s with 38 of 52 layers on the GPU, against 3.5 on the CPU alone. DeepSeek-V4.1, a 507 GB converted set, runs from an NVMe SSD behind 90 GiB of expert cache in RAM: 2.15 tokens/s on the CPU alone, 1.96 with attention on the GPU in 12.5 GiB of VRAM. [Fit a large model](https://nassor.github.io/cuca/local/placement/) explains each option, and [Run DeepSeek-V4.1](https://nassor.github.io/cuca/local/deepseek-v41/) walks through the largest model.

### Library mode

<img src="docs/static/mode-library.svg" alt="LocalModel::load reads a preset, a GGUF file or a checkpoint and starts an engine thread in your process. Your application sends a UnifiedRequest to it through a CucaClient and receives Text, Thinking and ToolCall blocks." width="660">

The model runs inside your program, through the same `CucaClient` as the HTTP providers. With `cuca` added with `--features provider-local-download` (the default model is downloaded on first use), plus `tokio` and `futures-util`:

```rust
use cuca::types::{MessageContentBlock, ProviderEndpoint};
use cuca::{CucaClient, LocalModel, LocalModelConfig, UnifiedRequest};
use futures_util::StreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Downloads the default model, Gemma 4 E2B Q4_0 (2.84 GB), on first use.
    let model = LocalModel::load(LocalModelConfig::default()).await?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(model)
        .build()?;

    let request = UnifiedRequest::new("local").add_user_message("Explain CUCA in one sentence.");
    let mut stream = client.generate_stream(request).await?;
    while let Some(block) = stream.next().await {
        if let MessageContentBlock::Text(text) = block? {
            print!("{text}");
        }
    }
    Ok(())
}
```

The [Local page](https://nassor.github.io/cuca/local/) covers the presets, the GPU features and the build flags.

### Server mode

<img src="docs/static/mode-server.svg" alt="HTTP clients call the model server, which answers the OpenAI chat route, the model list, health, metrics and a stats API, and runs each request on one of its local models. cuca tui or Prometheus reads the stats and metrics." width="660">

A `serve` section answers `POST /v1/chat/completions` the way vLLM and llama.cpp's server do, with Prometheus metrics and a stats API. `cuca run` reads one KDL file. Save this as `cuca.kdl`:

```kdl
serve {
    stats_api #true

    model {
        source "qwen3-0.6b-q8_0"
    }
}
```

Start it from the repository root; this command runs the same on Linux, macOS and Windows (PowerShell):

```
cargo run --release --no-default-features --features server --bin cuca -- run --config cuca.kdl
```

The server listens on `http://127.0.0.1:8000`. The [Serve a model over HTTP](https://nassor.github.io/cuca/guides/serve-a-model/) guide sends a first chat completion and opens the terminal UI.

### Balancer mode

<img src="docs/static/mode-balancer.svg" alt="HTTP clients call the balancer, which sends each request to one of three model servers and polls each one's health, models and stats." width="660">

A `balance` section spreads chat requests over several model servers and streams each answer back unchanged. Its default policy keeps a conversation on the server that already caches its prompt prefix:

```kdl
balance {
    listen "127.0.0.1:8080"
    upstreams "http://10.0.0.1:8000" "http://10.0.0.2:8000"
}
```

The same `cuca run --config cuca.kdl` starts it. A file with both sections runs the server and the balancer in one process, and the balancer then routes to the local models as well as to the listed servers. The [Balancer page](https://nassor.github.io/cuca/server/balancer/) covers the policies, health checks and retries.

## Benchmarks

Measured on 2026-12-09 on one machine: AMD Radeon AI PRO R9700 (32 GB), Ryzen 9 9900X, 64 GB of RAM, Linux 7.0, Vulkan through Mesa 26.0.8 RADV. cuca runs `examples/local_model` with greedy decoding (`--temperature 0`), a request for up to 300 tokens on one short prompt after a warm-up request, and reports tokens/s after the first token, median of 3 runs. llama.cpp (commit `4e79b86`, Vulkan) runs `llama-bench -ngl 99 -p 512 -n 128 -r 3` on the same files; its tg128 is shown.

| Model | File | cuca tokens/s | llama.cpp tokens/s |
|---|---|---:|---:|
| Qwen4-35B-A3B | UD-Q4_K_M | 97.7 | 91.1 |
| Qwen3 0.6B | Q8_0 | 407.3 | 458.2 |
| Qwen3 1.7B | Q8_0 | 199.1 | 237.4 |
| Qwen3.5 0.8B | Q8_0 | 361.4 | 316.6 |
| Gemma 3 1B | Q4_0 | 373.2 | 329.1 |
| Gemma 4 E2B | Q4_0 | 175.8 | 193.8 |
| OLMo 2 1B | Q4_0 | 443.8 | 425.9 |
| OLMoE 1B-7B | Q4_0 | 417.1 | 463.4 |
| Granite 3.3 2B | Q4_0 | 252.1 | 219.4 |
| SmolLM3 3B | Q4_0 | 211.4 | 217.8 |
| Ministral 3 3B | Q4_0 | 216.0 | 174.1 |
| Phi-4-mini | Q4_0 | 188.8 | 183.5 |

Qwen4-35B-A3B on the same card:

- Decode on ROCm 7.15 (`rocm:0`): 96.9 tokens/s, the same method.
- Prefill: llama.cpp pp512 is 2,887 tokens/s. No cuca figure: the example's time to first token includes kernel compilation for a long prompt.
- Speculative decoding on Vulkan (`tests/provider_local_mtp.rs`, 3 prompts of 128 tokens, output identical to plain greedy): the in-trunk head with `draft_vocab "qwen4"` gives 125.7 tokens/s at 3 draft tokens and 135.1 at 4, against 99.7 plain (1.26x, 1.36x); the DFlash 2 drafter at 5 gives 114.5 against 97.9 (1.17x). The tables on the [drafting page](https://nassor.github.io/cuca/local/drafting/) come from another run with other prompts (a function, a list, a story): 1.08x and 1.15x over the three, 1.33x and 1.44x on the code prompt.

These are single-machine figures, and runs of one model spread by about 10 %. Replies end at the model's end of turn (33 to 258 tokens) while tg128 always generates 128 tokens, so the columns measure related but not identical work. cuca is slower on Qwen3 0.6B and 1.7B, Gemma 4 E2B and OLMoE, and on SmolLM3 3B within that spread. The [GPU page](https://nassor.github.io/cuca/local/gpu/) has the same table and older CPU and split-model figures.

## Quick start

This streams a reply from a model served by llama.cpp through the client. Prerequisites: Rust 1.100 or newer, a checkout of this repository, and `llama-server` from llama.cpp with a Gemma 4 E4B GGUF file. About 15 minutes end to end. Every `cargo` command below runs the same on Linux, macOS and Windows (PowerShell).

1. Start the model server in its own terminal and leave it running. Replace `/path/to/model.gguf` with your GGUF file. The `google/gemma-4-e4b` repository on Hugging Face holds safetensors, so `llama-server -hf` cannot load it.

   ```
   llama-server -m /path/to/model.gguf --port 1234 --alias google/gemma-4-e4b
   ```

   From a second terminal, check that it serves the model.

   Linux/macOS:

   ```
   curl http://127.0.0.1:1234/v1/models
   ```

   Windows (PowerShell):

   ```
   curl.exe http://127.0.0.1:1234/v1/models
   ```

   You see a JSON object whose `data` array contains an entry with `"id": "google/gemma-4-e4b"`.

2. Create the demo crate and enter it.

   ```
   cargo new cuca-demo
   cd cuca-demo
   ```

   You see ``Creating binary (application) `cuca-demo` package``.

3. Add CUCA from your checkout with the llama.cpp provider. Replace `/path/to/cuca` with the path of this repository.

   ```
   cargo add cuca --path /path/to/cuca --features provider-llamacpp
   ```

   You see `Adding cuca (local) to dependencies`, then the feature list with `+ provider-llamacpp` enabled.

4. Add the async runtime and the stream extension trait.

   ```
   cargo add tokio --features macros,rt-multi-thread
   cargo add futures-util
   ```

   Each command prints `Adding <name> v<version> to dependencies`.

5. Replace `src/main.rs` with the demo below. The llama.cpp adapter defaults to `http://127.0.0.1:8080`, so the demo sets port 1234. No API key is needed.

   ```rust
   use cuca::types::{MessageContentBlock, ProviderEndpoint};
   use cuca::{CucaClient, UnifiedRequest};
   use futures_util::StreamExt;

   #[tokio::main]
   async fn main() -> Result<(), Box<dyn std::error::Error>> {
       let client = CucaClient::builder()
           .with_provider(ProviderEndpoint::LlamaCpp)
           .with_base_url("http://127.0.0.1:1234/v1")
           .build()?;

       let request = UnifiedRequest::new("google/gemma-4-e4b")
           .add_system_message("You are concise.")
           .add_user_message("Explain CUCA in one sentence.");

       let mut stream = client.generate_stream(request).await?;
       while let Some(chunk) = stream.next().await {
           if let Ok(MessageContentBlock::Text(text)) = chunk {
               print!("{text}");
           }
       }
       Ok(())
   }
   ```

6. Run the demo.

   ```
   cargo run
   ```

   Gemma 4 E4B's reply streams to your terminal and the process exits when it ends. The demo prints `Text` blocks and drops `Thinking` ones, so a reasoning model shows nothing until its reasoning is done.

Next: any OpenAI-compatible server (Ollama at `http://localhost:11434/v1`, vLLM, a remote gateway) works with `provider-openai`, a different `with_base_url` and your model name. The `examples/` folder has a runnable demo for the client, every plugin and every service; most take `--base-url` and `--model` after `--`.

## Run the live tests

With a chat model on `http://127.0.0.1:1234` (a llama.cpp server works), run this on Linux, macOS and Windows (PowerShell):

```
cargo test --features "provider-llamacpp plugin-mcp plugin-sandbox plugin-memory service-entity-extraction plugin-guardrails plugin-subagent plugin-hitl plugin-web-search plugin-skills plugin-telemetry service-speculative plugin-session-log service-replay service-prompt-cache plugin-cost service-rate-limit service-vector-store plugin-redaction service-scheduler service-evals" -- --nocapture --test-threads=1
```

Without a reachable server, the tests print `SKIP` and pass. To target another server or make a skip fail, copy `cuca-test.example.kdl` to `cuca-test.kdl`, edit it, and add `config-kdl` to the features. The [integration tests guide](https://nassor.github.io/cuca/guides/integration-tests/) has the steps.

## License

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this project except in compliance with the License. You may obtain a copy of the License at <http://www.apache.org/licenses/LICENSE-2.0>.

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Copyright 2026 Nassor Frazier-Silva <nassor@gmail.com>
