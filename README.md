# Evolve LLM

[![Check](https://github.com/anthony-firn/evolve-llm/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/anthony-firn/evolve-llm/actions/workflows/check.yml)
[![License](https://img.shields.io/github/license/anthony-firn/evolve-llm)](LICENSE)

Run open language models on your own GPU from a web page, including models bigger than your
GPU's memory. A Rust inference engine, compiled to WebAssembly, computes every token in WebGPU
compute shaders; weights that don't fit stay in browser storage and are read as each token needs
them.

**[Try it in your browser](https://www.evolvetech.dev/play/evolve-llm/)** · nothing to install, no account, and with web search off no server sees your messages

<img src="docs/olmoe-1gb.webp" width="760" alt="OLMoE 1B-7B answering in Chrome with a 1 GB GPU budget: 1.7 tokens per second, 10.9 GB read from storage, 61% of experts already on the GPU">

<sub>An earlier version of the page, with a model list.</sub>

- **Bigger than your GPU.** Mixture-of-experts models keep attention on the GPU and stream only the experts each token picks.
- **Checked against references.** Final logits match Hugging Face transformers on five real models; tokenizers and chat templates match exactly. [Verification](#verification)
- **Same engine natively.** `evolve-llm run model.gguf` on Vulkan, Metal or Direct3D 12 through wgpu.
- **Embeddable.** A `createEngine()` SDK with TypeScript types. [Quickstart](https://www.evolvetech.dev/developers/llm/) · [contract](docs/embedding.md)

## Try it

Send a message on [the page](https://www.evolvetech.dev/play/evolve-llm/); the app picks and
downloads a model. WebGPU is required: Chrome or Edge 113 or later on Windows,
macOS, ChromeOS and Android; Safari 26 or later; Firefox 141 or later on Windows. **On Linux,
Chrome needs `chrome://flags/#enable-unsafe-webgpu` and Vulkan enabled.**

No prebuilt binaries yet; to run natively, [build from source](#build-from-source).

## Status

Early release, tested in Chrome on Linux with NVIDIA and Intel GPUs. Real models that have
replied in recorded runs: SmolLM2 135M, Qwen2.5 0.5B, Qwen3 0.6B and 4B, Llama 3.2 1B, OLMoE
1B-7B, Qwen3.6 35B-A3B (16.8 GB, on a 6 GB GPU), and in the [agent benchmark](docs/benchmark.md)
Qwen3 4B Instruct 2507, Qwen3.5 2B and 4B, and Qwen3-VL 2B. The other layouts (Qwen3-MoE, Mixtral, DeepSeek V2 and V3, Kimi K3.1) are checked
against transformers or llama.cpp on tiny random models. The largest models have not replied
yet; see [Limits](#limits).

## Verification

Six of the 17 checks: five against independent implementations, one browser against native.
[The full list](docs/verification.md) has all 17 and says which compare the engine with itself.

| Check | Reference | Result |
|---|---|---|
| Dequantization, 24 formats | gguf-py NumPy dequantizers | Equal within 1e-6 |
| Tokenization, 17 hard strings × 7 tokenizers | Hugging Face `tokenizers`; for Kimi K2 an independent tiktoken-rank encoder | Identical token ids |
| Chat templates, 10 conversations including tool calls | transformers `apply_chat_template` | Identical text |
| Final logits of five real models | transformers float32 over the same GGUF | Same top token; top-20 logits within 0.2% of the logit range |
| Qwen3-MoE, Mixtral, OLMoE, DeepSeek V3 and DeepSeek V2 Lite layouts (tiny random models converted by llama.cpp) | transformers float32 | Within 0.03% of the logit range, resident and streamed with a 4-expert cache |
| Browser reply, greedy | The native build on Vulkan | Identical text for SmolLM2 135M, Qwen2.5 0.5B, Qwen3 0.6B, Llama 3.2 1B and OLMoE 1B-7B (resident and streamed) |

## Measured speed

Speed has not been tuned against llama.cpp or WebLLM. Measured on one laptop's Intel integrated
GPU (15 GB of shared memory) in its battery power profile; runs vary by up to a third. The ranges
below are the lowest and highest values seen, not confidence intervals: the individual runs were not
saved, so no interval can be computed.

| Model, on the Intel GPU | Chrome | Native |
|---|---|---|
| SmolLM2 135M Q8_0 | reply 45 to 74/s | |
| Qwen2.5 0.5B Q4_K_M | reply 33 to 36/s | prompt 310 to 415/s |
| Llama 3.2 1B Q4_K_M | reply 22/s | |
| OLMoE 1B-7B Q2_K (7B parameters, 2.6 GB on the GPU) | reply 16/s | prompt 67 to 92/s, reply 15/s |
| OLMoE 1B-7B Q2_K with a 1 GB GPU budget | reply 1.7 to 1.9/s | reply 6/s |
| Llama 3.2 1B Q4_K_M with a 300 MB GPU budget (every layer read per token) | | reply 1.9/s |

[More speeds](docs/verification.md#measured-speed), including the RTX 3050.

## How it compares

- [WebLLM](https://github.com/mlc-ai/web-llm) runs models compiled to MLC format on WebGPU.
- [wllama](https://github.com/ngxson/wllama) is llama.cpp in WebAssembly; layers that don't fit on the GPU run on the CPU.
- Evolve LLM runs GGUF on WebGPU in its own engine, streaming what doesn't fit from storage.

## Supported models

| | Supported |
|---|---|
| Dense | `llama` (Llama 2 and 3, Mistral, SmolLM2, TinyLlama), `qwen2` (Qwen2 and 2.5, Coder), `qwen3` |
| Mixture of experts | `qwen3moe`† (Qwen3 30B-A3B to Coder 480B-A35B), `llama` with experts† (Mixtral), `olmoe`, `deepseek2`† (DeepSeek V2, V3, V3.1 and R1, Kimi K2, Moonlight) |
| Hybrid linear attention | `qwen35`, `qwen35moe` (Qwen3.5 and 3.6, Gated DeltaNet); `kimi-k31`†, `kimi-k3`† (Kimi K3.1 Pro and K3, [details](docs/architecture.md#kimi-k31)) |
| Images | Qwen2.5-VL† and Qwen3-VL encoders from llama.cpp `mmproj` files |
| Attention | Grouped-query, multi-head latent (DeepSeek), DeepSeek sparse, YaRN and linear position scaling, Llama 3 rope factors |
| Weight formats (single or split GGUF files) | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, BF16, F32 |
| Tokenizers | Byte-level BPE (GPT-2, Llama 3, Qwen2, SmolLM, DeepSeek V3†, Kimi K2†) and SentencePiece-style BPE |
| Not yet | Gemma, Phi, gpt-oss, other new hybrid and sparse layouts (Qwen3.7 and 3.8, DeepSeek V4 and V4.1, GLM-5.x, MiniMax M3, MiMo V2.6), fused gate-up expert tensors |

† Checked on tiny random models or file headers; no full-size model has replied yet (see
Limits).

## How it works

Rust owns everything that touches the model; JavaScript handles the page, downloads and web
tools. [docs/architecture.md](docs/architecture.md) explains the kernels and streaming.

```
src/gguf.rs        GGUF headers from a file prefix, split files
src/quant.rs       Dequantization and GPU layouts of every weight format
src/iq_tables.rs   IQ code books from ggml (MIT, see NOTICE)
src/model.rs       Architectures and tensor names
src/tokenizer.rs   BPE and SentencePiece tokenizers
src/chat.rs        Chat templates through MiniJinja, with tools
src/gpu/           wgpu device, WGSL kernels, forward pass, weight streaming
src/source.rs      Where streamed weights are read from
src/session.rs     Prompt-prefix reuse and sampling
src/cpu.rs         A slow f32 reference forward pass for tests
src/vision.rs      Image encoders (Qwen2.5-VL, Qwen3-VL); src/gpu/vision.rs runs them
src/web.rs         WebAssembly bindings
web/               The page, worker, model catalog and web tools
```

## The chat app

Around the engine is one chat that can also do things: Pi's agent core and the loaded model
work in the Evolve VM (a Rust kernel in WebAssembly with a shell, `git` and `gh`), and a browser
engine reaches sites through Tor. A phone can use a computer's GPU, paired computers can split
one model, and visitors can opt in to sharing model pieces. See
[docs/workbench.md](docs/workbench.md) and [docs/browser.md](docs/browser.md).

The Tor route is experimental: it reads the relay list without checking the directory
authorities' signatures, and the engine names itself to every site, so it is not Tor Browser and
not for anyone who needs anonymity.

If you give it a GitHub token, use a fine-grained token for a single repository: the hosted page
shares its browser storage, where the token is kept, with the other apps on www.evolvetech.dev.

The [agent benchmark](docs/benchmark.md) measures each model together with the app's agent
loop and tools: eleven tasks, each in two wordings, one greedy run each, exported as
OpenTelemetry traces. In the first recorded run (2026-12-05) each model did 10 tasks (11 with the
vision task) in each of two wordings. Passed, with an exact 95% interval for the true pass rate
(it assumes the tasks are a random sample of the work a user would give; they were picked by
hand, so read the intervals as a guide to how little ten tasks can show):

| Model | Wording 1 | Wording 2 |
|---|---|---|
| Qwen3.5 4B | 10 of 10 (69% to 100%) | 10 of 10 (69% to 100%) |
| Qwen3 4B Instruct 2507 | 10 of 10 (69% to 100%) | 9 of 10 (55% to 100%) |
| Qwen3-VL 2B | 6 of 11 (23% to 83%) | 7 of 11 (31% to 89%) |
| Qwen3.5 2B | 6 of 10 (26% to 88%) | 4 of 10 (12% to 74%) |

Both wordings together, Qwen3.5 4B passed 20 of 20 tasks: the true rate is at least 74% (a
one-sided 95% bound). The other three, 19 of 20, 13 of 22 and 10 of 20, have task-resampling
bootstrap intervals of 85% to 100%, 32% to 82% and 20% to 80%, which can be too narrow at this size.

The models are compared on the same tasks, within one wording. For example, in wording 2 Qwen3.5 2B
scored 60 points below Qwen3.5 4B (interval -90 to -30, 10 paired tasks); the reference there is
the best scorer, picked after seeing the scores. Wording 1 of Qwen3 4B Instruct 2507 against
Qwen3.5 4B had no differing task, so no interval exists. Run-to-run noise is not measured: each
task ran once per wording, so there are no repeats, and times are from a single run. All of this is
in the [benchmark page](docs/benchmark.md#results).

## Build from source

You need Rust with the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` matching
`Cargo.lock`, Python 3 and Node.js 20 or later.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
python3 tools/build_web.py           # writes dist/; uses wasm-opt when installed
python3 tools/serve_local.py         # http://localhost:8080/play/evolve-llm/
```

Any static host works ([content security policy](docs/architecture.md#in-the-browser)). The
native command line runs the same engine:

```sh
cargo build --release
./target/release/evolve-llm run model.gguf --chat --prompt "Hello" -n 128
./target/release/evolve-llm run model-00001-of-00004.gguf --gpu-mem 4000 --chat --prompt "Hello"
./target/release/evolve-llm check model.gguf --prompt "The capital of France is"   # GPU vs CPU
```

`--gpu-mem` is a weight budget in MB; the rest streams. `EVOLVE_LLM_LAYOUT=compact` keeps
weights file-sized on the GPU.
[`hf:` paths](docs/architecture.md#models-larger-than-the-device) read from Hugging Face.

## Tests

```sh
cargo test --release                 # units, fixtures, and GPU tests when models are present
npm test                             # browser modules
python3 tests/browser_test.py --model path/to/model.gguf [--gpu-mem 1] [--download]
```

GPU and model tests skip themselves without a GPU adapter or the GGUF files in
`$EVOLVE_LLM_MODELS`. [More tests](docs/verification.md#running-the-tests).

## Limits

- The largest models (Qwen3 235B-A22B, Qwen3 Coder 480B-A35B, DeepSeek V3.1, Kimi K2, Kimi
  K3.1 Pro) have not produced a reply yet. Over the test laptop's connection one token of Kimi
  K3.1 Pro would take about 1.4 hours (`evolve-llm plan`'s bytes per token at the
  measured download speed). The CLI and a pasted link
  still run them; the app no longer offers them.
- Kimi K3.1 is checked on a tiny random model, not the original weights; other limits are in
  [docs/architecture.md](docs/architecture.md#kimi-k31).
- Small models use tools unreliably and often answer wrongly even with good search results.
- The file-sized layout that streaming uses decodes slower than the expanded one used when a
  model fits ([30 to 40% on the test laptop](docs/architecture.md#weight-layouts)).

## License

Apache 2.0. The IQ code books and block decoders derive from ggml (MIT); see NOTICE. Models are
not part of this repository; each one keeps its own license, shown in the model list in Settings.
