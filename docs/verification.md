# Verification and measured speed

How Evolve LLM is checked, what it measured on the test laptop, and how to run the tests. The
[README](../README.md#verification) shows six of these checks and the measured speeds;
[architecture.md](architecture.md#verification) describes what each test file does.

## Verification

Seven of these 17 checks compare the engine with an independent implementation: the first five
rows, the NumPy transcription of Kimi K3.1 and llama.cpp. Their reference results come from
`tools/make_fixtures.py`, `tools/make_tiny_models.py`, `tools/make_header_fixtures.py` and
`tools/ref_kimi_k31.py`. The other ten compare the engine with itself: its CPU reference,
streamed against resident, one engine against several, and the browser against the native build.

| Check | Reference | Result |
|---|---|---|
| Dequantization, 24 formats | gguf-py NumPy dequantizers | Equal within 1e-6 |
| Tokenization, 17 hard strings × 7 tokenizers | Hugging Face `tokenizers`; for Kimi K2 an independent tiktoken-rank encoder | Identical token ids |
| Chat templates, 10 conversations including tool calls | transformers `apply_chat_template` | Identical text |
| Final logits of five real models | transformers float32 over the same GGUF | Same top token on all five; top-20 logits within 0.2% of the logit range (5 models, one prompt each; the engine's own logits were not saved, so no interval) |
| Qwen3-MoE, Mixtral, OLMoE, DeepSeek V3 and DeepSeek V2 Lite layouts (tiny random models converted by llama.cpp) | transformers float32 | Within 0.03% of the logit range, resident and streamed with a 4-expert cache |
| All 25 weight formats on the GPU, in both layouts and fully streamed | `src/cpu.rs` | Within 0.2% of the logit range (the bound in `tests/synthetic.rs`) |
| Streamed against resident runs of Llama 3.2 1B and OLMoE 1B-7B | The same engine with everything on the GPU | Identical greedy replies |
| Kimi K3.1 layout (tiny random model, akopytko/tiny-kimi-k3.1-pro-GGUF), dense and with the indexer's top-k at 8 | `tools/ref_kimi_k31.py`, float64 NumPy written from llama.cpp's graph | Within 0.06% of the logit range, resident and streamed |
| Llama 3.2 1B read from Hugging Face (`hf:` path, streamed) | The same model from a local file | Identical greedy replies |
| The same tiny Kimi K3.1 in llama.cpp 2cbfc3c (`kimi_k31_matches_llama_cpp`), dense on 7 tokens and with sparse attention selecting on 22 | llama.cpp's CPU logits (all 163,840 compared once; the test keeps its top 256) | Within 0.17% of the logit range, correlation 0.999995 and up, the same top 10 and most likely token, resident and streamed; llama.cpp rounds activations to bf16, which accounts for the difference |
| Kimi K3.1 Pro IQ1_S headers (14 parts) | The engine's shape and format checks, over the network | Every tensor accepted |
| Kimi K3.1, DeepSeek V3, Qwen3 MoE (tiny) and Llama 3.2 1B split across three engines (`split_across_devices_matches_one_device`) | The model on one engine | Bit-identical logits, resident and streamed (layer-by-layer prompts included; within the test's bound of 0.1% of the logit range where a stage's share fits its budget and uses the faster layout); the same greedy text over two turns |
| A phone using a computer (`tests/remote_browser_test.py`): a Pixel 7 profile in a browser with no GPU adapter, SmolLM2 135M loaded onto the computer from the phone | The model run directly on the computer | Identical replies, also after the phone reloads and reconnects to the model still loaded; with `--pi-hf` Qwen2.5 0.5B, Pi on the phone wrote a file with a tool call |
| A phone as the helper (`tests/devices_browser_test.py --helper-device "Pixel 7"`) | The model alone | Identical reply; the phone offered its default 1.5 GiB (`web/split.mjs`) and ran the later layers |
| A chat device and a helper (`tests/devices_browser_test.py`), SmolLM2 135M from Hugging Face | The model alone in a third browser | Identical reply, with the layers split between the two and each reading only its share from Hugging Face; the same with both streaming their layers |
| Two visitors sharing pieces (`tests/swarm_browser_test.py`), SmolLM2 135M read from Hugging Face | The first visitor's reply | Identical; the second received 219 MB from the first over WebRTC and 4 KB from Hugging Face; the same on evolvetech.dev through public Nostr relays |
| Browser reply, greedy | The native build on Vulkan | Identical text for SmolLM2 135M, Qwen2.5 0.5B, Qwen3 0.6B, Llama 3.2 1B and OLMoE 1B-7B (resident and streamed) |

The tiny-model tests build a random model of each mixture-of-experts layout with
transformers, convert it with llama.cpp's `convert_hf_to_gguf.py`, and require the engine to
reproduce PyTorch's logits for a whole prompt at once and token by token. They cover sigmoid
routing with a selection bias, group-limited choice, shared experts, leading dense layers,
query compression, latent attention and YaRN. The tokenizer and template checks for DeepSeek
V3.1 and Kimi K2 read only the header of the first file, fetched with a range request.

## Measured speed

Measured on one laptop with its battery power profile active: an Intel integrated GPU with 15 GB
of shared memory, and an RTX 3050 Laptop GPU that the profile held at its lowest clocks. Expect
more from a desktop GPU. "Prompt" is tokens read per second; "reply" is tokens generated per
second. These are the figures on the [project page](https://www.evolvetech.dev/projects/evolve-llm/).

| Model, on the Intel GPU | Chrome | Native |
|---|---|---|
| SmolLM2 135M Q8_0 | reply 45 to 74/s | |
| Qwen2.5 0.5B Q4_K_M | reply 33 to 36/s | prompt 310 to 415/s |
| Llama 3.2 1B Q4_K_M | reply 22/s | |
| OLMoE 1B-7B Q2_K (7B parameters, 2.6 GB on the GPU) | reply 16/s | prompt 67 to 92/s, reply 15/s |
| OLMoE 1B-7B Q2_K with a 1 GB GPU budget | reply 1.7 to 1.9/s | reply 6/s |
| Llama 3.2 1B Q4_K_M with a 300 MB GPU budget (every layer read per token) | | reply 1.9/s |

On the RTX 3050 Laptop GPU (6 GB; Vulkan, native), [frontier.json](frontier.json) records the reply
speed of each model benchmarked with `evolve-llm bench` (256 prompt tokens, then 64 greedy tokens):
from 218 tokens/s for SmolLM2 135M down to 20 for Qwen3.5 4B among models that fit on the GPU. Qwen3.6 35B-A3B, a 16.8 GB file,
replied there at 1.5 tokens/s with a 4.5 GB GPU budget, reading its experts from the drive, 62%
of them served from the GPU's expert cache (an 80-token `evolve-llm run`, commit f871769).

Models read from Hugging Face go at the speed of the connection. On 2026-11-22 the laptop read
11 MB/s from Hugging Face and its mirrors over nine connections (1.5 to 1.9 MB/s over one), and
1.5 GB/s from its drive ([frontier.json](frontier.json), `read_rates_how`). From
`evolve-llm plan`'s per-token reads, a token of Kimi K3.1 Pro reads about 56.7 GB, which would
take about 1.4 hours over that connection, and a token of Kimi K2 about 6.8 s from a local copy
(commit 08a9ee8). Neither has been run to a reply.

Speeds vary by up to a third between runs on this power-limited machine. The "a to b" ranges above
are the lowest and highest values seen; the individual runs were not saved, so there is no median or
95% interval and the sample size is unknown (a single run where one figure is given). Streamed speed depends
on how much of the model the file cache holds and on how fast storage is. Chrome reads opened
files through `FileReaderSync`, and each expert layer waits for the GPU to report its choices,
so streaming in the browser is slower than native.

## Running the tests

```sh
cargo test --release                 # units, fixtures, and GPU tests when models are present
npm test                             # browser modules
python3 tests/browser_test.py --model path/to/model.gguf [--gpu-mem 1] [--download]
python3 tests/stream_browser_test.py --model path/to/model.gguf --hf owner/repo/model.gguf   # read from Hugging Face
python3 tests/pi_real_model_browser_test.py --runtime dist model.gguf [...]                  # Pi tool calls, real models
python3 tests/swarm_browser_test.py                                                         # two visitors sharing pieces
python3 tests/devices_browser_test.py [--memory 0.05]                                       # one model on two devices
python3 tests/remote_browser_test.py [--pi-hf owner/repo/file.gguf]                         # a phone using a computer
python3 tools/build_vm.py && python3 tests/vm_browser_test.py                               # the Evolve VM
python3 tests/vm_terminal_browser_test.py                                                   # its terminal, typed into
python3 tests/vm_github_browser_test.py && python3 tests/vm_pi_browser_test.py               # git, gh and Pi, fake GitHub
python3 tests/chat_github_real_model_test.py --runtime dist model.gguf                     # a real model in the chat: clone to merge
python3 tools/bench_run.py [--dry-run]                                                      # the agent benchmark (docs/benchmark.md)
python3 tests/bench_tools_test.py                                                           # its tools: OTLP export, results, dry run
```

GPU and model tests look for GGUF files in `$EVOLVE_LLM_MODELS` (default
`~/.cache/evolve-llm/models`) and skip themselves when the files or a GPU adapter are missing.
Regenerating fixtures needs Python with numpy, torch, transformers 4.57, accelerate,
tokenizers, sentencepiece and gguf, and a llama.cpp checkout for its converter. The Kimi K3.1
fixtures need only NumPy and the tiny model `tiny-k31-bf16.gguf` from
akopytko/tiny-kimi-k3.1-pro-GGUF:

```sh
python3 tools/ref_kimi_k31.py $EVOLVE_LLM_MODELS/tiny-k31-bf16.gguf tests/fixtures/tiny-kimik31.json
python3 tools/ref_kimi_k31.py $EVOLVE_LLM_MODELS/tiny-k31-bf16.gguf tests/fixtures/tiny-kimik31-topk8.json --top-k 8
```

`tests/fixtures/k31-llama-cpp.json` holds llama.cpp's largest logits for the same model and two
prompts, from `llama-eval-callback -m <model> -p <prompt> -n 1` with its tensor printer patched
to print every value at full precision (the fixture records the prompts and tokens).
