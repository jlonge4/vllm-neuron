# Ragged mixed batching beats vanilla vllm-neuron (fork branch `mixed-fused-attn`)

Llama-3.1-8B shapes (Hermes-3-Llama-3.1-8B), trn2.3xlarge, TP4 LNC2, bf16, 8192 in / 1024 out,
max-num-seqs 8. Vanilla: unmodified vllm-neuron 0.32.0.1.3.0 image. Ragged: one NKI kernel attends the
prompt chunk and all decode rows of a step; 4096-token chunks next to decodes, a lone prompt prefills
whole with flash attention (`prefill_first_segment_flash`).

| conc | arm | TTFT p90 ms | TPOT p90 ms | ITL p99 ms | E2E p90 / p99 s | out tok/s |
|---|---|---|---|---|---|---|
| 1 | vanilla | 423 | 9.90 | 12.3 | 10.55 / 10.55 | 97.1 |
| 1 | ragged mixed | 395 | 9.31 | 11.8 | 9.92 / 9.92 | 103.3 (+6.3%) |
| 4 | vanilla | 1589 | 14.70 | 15.9 | 15.46 / 15.46 | 265.0 |
| 4 | ragged mixed | 1525 | 14.14 | 15.3 | 15.03 / 15.50 | 272.9 (+3.0%) |
| 8 | vanilla | 3162 | 22.47 | 21.9 | 23.44 / 23.45 | 349.7 |
| 8 | ragged mixed | 1310 | 20.60 | 221.2 | 21.68 / 24.26 | 378.2 (+8.1%) |

Worse than vanilla at c8: ITL p99 (a decode token in a step with a 4096-token chunk) and E2E p99.
Vanilla ran with a 4096-token budget; ragged with 8192.

## All ragged runs so far

GPU-style mixed batching: each step runs every running decode plus one prompt chunk, and one NKI kernel
(`vllm_neuron/functional/attention/ragged_attention.py`) does the attention for the chunk rows and all
decode rows in one loop. Enable with `mixed_batching`, `mixed_shared_projections`, `prefill_prefix_flash`
and `mixed_ragged_attention` in `neuron_config`.

First proof of concept, Llama-3.1-8B shapes (Hermes-3-Llama-3.1-8B), trn2.3xlarge, TP4 LNC2, bf16,
8192 in / 1024 out, max-num-seqs 8, 1024- or 4096-token chunks next to running decodes. "+ first-seg flash" adds an 8192-token budget (a lone prompt prefills in one step) and `prefill_first_segment_flash` (a prompt with no cache runs plain flash attention). Vanilla is the unmodified vllm-neuron 0.32.0.1.3.0
image with a 4096-token budget.

| conc | arm | TTFT p90 ms | TPOT p90 ms | ITL p99 ms | E2E p90 s | out tok/s |
|---|---|---|---|---|---|---|
| 1 | vanilla | 423 | 9.90 | 12.3 | 10.55 | 97.1 |
| 1 | ragged mixed C=1024 | 1291 | 9.33 | 11.8 | 10.83 | 94.6 (-2.6%) |
| 1 | ragged mixed C=4096 | 1359 | 9.31 | 11.7 | 10.88 | 94.1 (-3.1%) |
| 1 | ragged mixed C=4096 + first-seg flash | 395 | 9.31 | 11.8 | 9.92 | 103.3 (+6.3%) |
| 4 | vanilla | 1589 | 14.70 | 15.9 | 15.46 | 265.0 |
| 4 | ragged mixed C=1024 | 1279 | 14.59 | 97.6 | 16.18 | 259.1 (-2.2%) |
| 4 | ragged mixed C=4096 | 1527 | 14.14 | 15.2 | 15.78 | 270.7 (+2.1%) |
| 4 | ragged mixed C=4096 + first-seg flash | 1525 | 14.14 | 15.3 | 15.03 | 272.9 (+3.0%) |
| 8 | vanilla | 3162 | 22.47 | 21.9 | 23.44 | 349.7 |
| 8 | ragged mixed C=1024 | 1804 | 21.43 | 99.7 | 23.54 | 358.0 (+2.4%) |
| 8 | ragged mixed C=4096 | 1719 | 20.61 | 220.9 | 22.47 | 376.0 (+7.5%) |
| 8 | ragged mixed C=4096 + first-seg flash | 1310 | 20.60 | 221.2 | 21.68 | 378.2 (+8.1%) |

Kernel timings vs the split kernels: `TACTICS.md`. Full tables and files: `RESULTS_MIXED_LEAN.md`.

# vLLM Neuron Plugin

The vLLM Neuron plugin is the recommended serving solution for large language models on AWS Trainium. It extends [vLLM](https://docs.vllm.ai/) with a Neuron backend, providing the same vLLM APIs and configuration you are already familiar with.

> **If you are using vLLM with NxD Inference (0.5.x plugin version),** see the [release-0.5.3 branch](https://github.com/aws-neuron/private-vllm-neuron/tree/release-0.5.3) and the [NxD Inference + vLLM documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/index.html). To migrate to the plugin based on 0.21.0+, see the [migration guide](docs/getting-started/migration-nxdi-to-vllm-neuron.md).

## Installation

```bash
git clone -b release-0.32.0.1.3.0 https://github.com/vllm-project/vllm-neuron.git
cd vllm-neuron
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .
```

This installs the vLLM Neuron plugin from source along with vLLM and the required Neuron SDK packages. See [Version](#version) for the full compatibility matrix.

**For detailed environment setup and instance selection**: See the [Setup guide](docs/getting-started/setup-guide.md).

## Quick Start

Run the following command from a shell terminal in the local or instance environment (`vllm` must be in the path) where vLLM is configured:

```bash
vllm serve openai/gpt-oss-20b \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4
```

## Supported Models

Models listed below are tested end-to-end on Neuron hardware with correctness validation and performance benchmarking.

| Family | Model | Type | Instance | Correctness | Perf Test | Perf Tuning |
|---|---|---|---|---|---|---|
| Llama 3 | 1B, 8B, 70B | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| GPT-OSS | 20B, 120B | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3 | 32B (Dense) | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-VL | 32B (Dense) | Multimodal | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-Embedding | 8B | Embedding | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-ASR | 1.7B | Audio | Trn2, Trn3 | ✅ | ✅ | In progress |

- **Correctness** — Accuracy validation passing (logit comparison, dataset accuracy validation)
- **Perf Test** — Performance benchmark tests tracked across releases
- **Perf Tuning** — Active optimization work being done

> **Note:** This list includes only the models currently supported in the latest plugin version and does not include models under development or on roadmap.

For the exact Hugging Face checkpoints that are tested, see [Validated checkpoints](docs/model-recipes/index.md#validated-checkpoints).

Performance improvements are delivered incrementally with each Neuron release.

### Community Contributions

The [`contrib/`](contrib/) folder hosts community-contributed models. These are maintained by the community and may have limited testing compared to the officially-supported models above. To use one, or to contribute your own model, see [contrib/README.md](contrib/README.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Features

Feature support is at the framework level. See the model cards in [`docs/model-recipes/`](docs/model-recipes/) for per-model feature availability and the [features guide](docs/guides/features-guide.md) for configuration details.

| Category | Feature | Status |
|---|---|---|
| **Serving** | Continuous batching | ✅ |
| | OpenAI-compatible APIs | ✅ |
| | Embedding API (`/v1/embeddings`) | ✅ |
| | Streaming | ✅ |
| | Structured outputs (JSON, regex, grammar) | ✅ |
| | Tool calling | ✅ |
| | LoRA adapters | ✅ |
| | Weight reload API | ❌ |
| | Sleep mode (sleep/wake_up API) | ❌ |
| **Parallelism** | Tensor parallelism (TP) | ✅ |
| | Sequence parallelism (SP) | ✅ |
| | Data parallelism (DP) | ✅ |
| | Expert parallelism (EP) | ✅ |
| | Encoder parallelism | ✅ |
| | Pipeline parallelism (PP) | ❌ |
| | Context parallelism (CP) | ✅ |
| **Performance** | Paged KV cache | ✅ |
| | Prefix caching | ✅ |
| | Segmented prefill | ✅ |
| | Chunked prefill (mixed batching) | ❌ |
| | Disaggregated inference (1P1D, xPyD) | ✅ |
| | Async scheduling | ✅ |
| | On-device sampling (top-k, top-p, temperature) | ✅ |
| | KV cache offloading | ✅ |
| | Disaggregated encoder (EPD) | ✅ |
| **Compilation** | torch.compile (native PyTorch) | ✅ |
| | torch.compile (XLA backend) | ✅ |
| | Compile cache (local/remote) | ✅ |
| | CPU compilation | ✅ |
| **Runtime** | Model Runner V2 | ✅ |
| **Speculative Decoding** | EAGLE3 | ✅ |
| | MTP | ✅ |
| **Quantization** | BF16 | ✅ |
| | FP8 | ✅ |
| | Quantized KV cache (FP8) | ✅ |
| | MXFP4 weights (Trn3) | ✅ |
| | MXFP8 weights (Trn3) | ✅ |
| **Multimodal Inputs** | Images + text | ✅ |
| | Videos + text | ✅ |
| | Audio | ✅ |
| **Observability** | Production metrics (`/metrics` endpoint) | ✅ |
| | Profiler API | ✅ |

**Status legend:**

- ✅ Supported — integrated and tested for at least one model
- ❌ Not supported — may be considered for future releases

For what to use in place of a feature that is not supported, see [Features not yet supported](docs/guides/features-guide.md#features-not-yet-supported).

## Documentation

Full documentation sources are found in [`docs/`](docs/). These docs are published to [awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html).

**Deploying supported models:**

| Folder | What's inside |
|---|---|
| [`docs/getting-started/`](docs/getting-started/) | Setup, quickstarts, migration from NxD Inference |
| [`docs/guides/`](docs/guides/) | Features guide, configuration reference, metrics, profiling |
| [`docs/model-recipes/`](docs/model-recipes/) | Per-model deployment recipes |
| [`docs/tutorials/`](docs/tutorials/) | End-to-end walkthroughs (DI, prefix caching, etc.) |

**Implementing new models & optimizing performance:**

| Folder | What's inside |
|---|---|
| [`docs/model-dev/`](docs/model-dev/) | Model onboarding, CPU development, etc. |
| [`docs/design/`](docs/design/) | Architecture deep dives (parallelism, DI, prefix caching, etc.) |

## Version

Starting with 0.21.0, the vLLM Neuron plugin version follows the format `<vLLM version>.<plugin version>` (e.g., `0.21.0.1.0.0` means vLLM 0.21.0, plugin version 1.0.0). Model implementations live directly in the plugin and NxD Inference is no longer a dependency. Customers on 0.5.x can migrate using the [migration guide](docs/getting-started/migration-nxdi-to-vllm-neuron.md).

| vLLM-Neuron Plugin | vLLM Version | Neuron SDK | NxD Inference | Instance Support | Status | Documentation |
|---|---|---|---|---|---|---|
| 0.32.0.1.3.0 (latest) | 0.32.0 | 2.34 | Not required | Trn2, Trn3 | GA | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.29.0.1.2.0 | 0.29.0 | 2.33 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.24.0.1.1.0 | 0.24.0 | 2.32 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.21.0.1.0.0 | 0.21.0 | 2.31 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.5.3 | 0.16.0 | 2.31 | 0.10.x | Trn1, Trn2, Trn3, Inf2 | Maintenance | [NxDI + vLLM on Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/index.html) |

## Issues

Report bugs or request features: [GitHub Issues](https://github.com/vllm-project/vllm-neuron/issues)

## Code of Conduct

This project follows the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct). For more information, see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact <opensource-codeofconduct@amazon.com>.

## License

Apache-2.0
