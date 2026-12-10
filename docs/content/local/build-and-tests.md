+++
title = "Build requirements"
description = "What to install before you build provider-local and each GPU feature, why to build for the host CPU, and the one command that runs the live local tests."
template = "page.html"
aliases = ["providers/local/build-and-tests/"]
weight = 13
+++

# Build requirements

<dl class="page-facts">
<dt>In one line</dt>
<dd><code>provider-local</code> needs only Rust and a build for your own CPU; the download and distributed features add a C compiler. Vulkan and Metal need nothing more to build; CUDA and ROCm add a C++ compiler and a one-time download. The GPU driver is a system library the program loads when it runs.</dd>
<dt>You need</dt>
<dd>Rust 1.100 and the <code>provider-local</code> feature; a C compiler for <code>provider-local-download</code>, <code>provider-local-distributed</code> or <code>provider-local-full</code>.</dd>
<dt>Read this if</dt>
<dd>Your build fails on a native dependency, the engine runs slowly, or you want to run the local live tests.</dd>
</dl>

## What to install

| Feature | Needed at build time |
|---|---|
| `provider-local` | nothing beyond Rust |
| `provider-local-convert`, `-drafters`, `-deepseek41`, `-qwen4` | nothing beyond Rust |
| `provider-local-download`, `-distributed`, `-full` | a C compiler |
| `provider-local-vulkan`<br>`provider-local-metal` | nothing beyond `provider-local` |
| `provider-local-cuda`<br>`provider-local-rocm` | a C++ compiler, and network access on the first build to download a prebuilt LLVM |

- `provider-local-download` and `provider-local-distributed` (and so `provider-local-full`) need a C compiler because their dependency tree builds `aws-lc-sys`, the C library behind `aws-lc-rs`, the TLS crypto provider of their HTTP client. The core, `provider-local`, has no HTTP client and builds no C. On x86_64 and ARM64 Linux and macOS and on x86_64 Windows a C compiler is all it needs: no CMake, and no NASM, because x86_64 Windows uses prebuilt NASM objects. ARM64 Windows also needs clang-cl, the "C++ Clang Compiler for Windows" component of the Visual Studio Build Tools. The engine, the tokenizer and the chat templates are Rust.
- `provider-local-vulkan` and `provider-local-metal` add no native code to the build: the graphics backends are Rust.
- `provider-local-cuda` and `provider-local-rocm` download and link a prebuilt LLVM on the first build and compile a few C++ files against it, so they need a C++ compiler: `g++` or `clang++` on Linux; the Visual Studio Build Tools and the Xcode command-line tools already include one. The download is cached. The CUDA toolkit and the ROCm SDK are not needed to build. `provider-local-rocm` builds on Linux and on Windows.
- Do not build with `--all-features`. On Windows it fails to link. The feature set to use instead is on [The feature matrix](@/reference/features.md).
- The crate has no default provider, so every `cargo` command that builds the engine names its feature, for example `--features provider-local`.

## GPU drivers

A GPU build does not need the GPU or its driver. The driver is a system library that the program loads when it runs, for example the Vulkan loader. Install the normal driver for your GPU. On Windows, ROCm also needs AMD's HIP runtime files; the steps are on [Run on a GPU](@/local/gpu.md).

A missing driver or GPU fails `LocalModel::load` with a `CucaError::Provider` such as `device Cuda(N): K such device(s) found (missing driver or GPU?)`. The messages are on [Limits and errors](@/local/limits-and-errors.md).

## Build for your CPU

The CPU engine, built on the `candle` tensor library, picks its quantized SIMD kernels when it compiles. SIMD kernels handle many numbers per instruction. A generic build, without `-C target-cpu=native`, is several times slower. Set the flag before every `cargo build`, `cargo run` and `cargo test` of the engine.

```bash,name=Linux and macOS: build for the host CPU
export RUSTFLAGS="-C target-cpu=native"
```

```powershell,name=Windows (PowerShell): build for the host CPU
$env:RUSTFLAGS = "-C target-cpu=native"
```

The variable lasts for the current terminal session. A binary built this way runs only on CPUs that have the instructions of the machine that built it.

## Run the live tests

The live tests run one real model per invocation, on the CPU unless you choose a GPU, and need no server. They read one gitignored file, `cuca-test.kdl`, in the repository root. This file selects the model:

```kdl,name=cuca-test.kdl
local {
    model {
        source "qwen3-0.6b-q8_0"
    }
}
```

```bash,name=Runs the same on all three platforms
cargo test --release --features provider-local-full --test provider_local -- --test-threads=1 --nocapture
```

Result: the first run downloads the model, a 0.64 GB file. Then `cargo` reports `test result: ok` for `provider_local`. `--test-threads=1` runs one test at a time.

- With no `cuca-test.kdl`, or no model in it, each test prints `SKIP: local model not available: ...` and passes. `require_live #true` at the top of the file turns that skip into a failure.
- For a GPU, add `device "vulkan"` inside the `model` node and build with the matching feature as well, here `--features provider-local-vulkan,provider-local-full`.
- `cuca-test.example.kdl`, next to the file, lists every key. The keys are on [Configuration files](@/reference/environment.md), and the steps for the llama.cpp suites are in [Run the live integration suites](@/guides/integration-tests.md).
