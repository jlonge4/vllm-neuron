# Ragged mixed batching for vllm-neuron

This fork branch (`mixed-fused-attn`) adds GPU-style mixed batching to vllm-neuron. Each step runs
every running decode plus one prompt chunk, and one NKI kernel does the attention for all of them.

## Results

Hermes-3-Llama-3.1-8B on one trn2.3xlarge (TP4, LNC2, bf16), 8192 input and 1024 output tokens.
Both versions use the same settings: 64 max sequences, 8192-token budget, same KV cache size.
"Vanilla" is the unmodified vllm-neuron 0.32.0.1.3.0 image.

![Node output vs interactivity, ragged vs vanilla](docs/images/ragged_vs_vanilla_c1-64.png)

| Concurrency | Vanilla tok/s | Ragged tok/s | Gain | TTFT p90 ms (vanilla / ragged) | TPOT p90 ms (vanilla / ragged) | ITL p99 ms (vanilla / ragged) |
|---|---|---|---|---|---|---|
| 1 | 97.2 | 103.3 | +6.2% | 402 / 396 | 9.91 / 9.31 | 12.3 / 12.3 |
| 2 | 161.6 | 178.8 | +10.7% | 772 / 888 | 12.00 / 10.81 | 14.0 / 12.9 |
| 4 | 266.1 | 272.7 | +2.5% | 1533 / 1525 | 14.65 / 14.15 | 15.9 / 15.4 |
| 8 | 351.0 | 378.3 | +7.8% | 3116 / 1310 | 22.40 / 20.60 | 21.8 / 220.8 |
| 16 | 609.0 | 609.3 | 0.0% | 5991 / 1570 | 25.54 / 25.21 | 22.0 / 286.6 |
| 32 | 751.8 | 736.2 | -2.1% | 11691 / 3210 | 41.16 / 42.40 | 31.1 / 292.6 |
| 64 | 752.0 | 737.8 | -1.9% | 55285 / 45179 | 41.15 / 42.58 | 31.8 / 290.5 |

What the numbers show:

- **Throughput.** Ragged is faster up to 8 concurrent users, equal at 16, and about 2% slower at 32 and 64.
- **Time to first token.** From 8 users up, ragged answers the first token 1.2x to 3.8x sooner,
  because new prompts no longer wait for other prompts to finish prefilling.
- **Worst-case token gap.** From 8 users up, ragged's p99 gap between tokens is about 290 ms, against
  22 to 32 ms for vanilla. A decode token that shares a step with a 4096-token chunk waits for the
  whole step. This is the main open problem.
- **64 users.** Both versions hold about 33 requests at once because the KV cache is full, so 64 looks
  like 32.

## How to turn it on

Set these in `neuron_config`: `mixed_batching`, `mixed_shared_projections`, `prefill_prefix_flash`,
`prefill_first_segment_flash` and `mixed_ragged_attention`, with `mixed_chunk_buckets: [4096]`.
The kernel is `vllm_neuron/functional/attention/ragged_attention.py`.

## Raw data

- Benchmark JSONs from `vllm bench serve`: `bench/final/s64vanilla_*` and `bench/final/s64ragged_*`.
- How often each compiled graph ran: `bench/final/s64ragged_e87a01a_buckets.txt`.
- Redraw the chart: `python bench/final/plot_frontier.py OUT.png TITLE "label=glob" "label=glob"`.
- Earlier runs and kernel notes: `RESULTS_MIXED_LEAN.md` and `TACTICS.md`.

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
