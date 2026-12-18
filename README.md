# Ragged mixed batching for vllm-neuron

This fork branch (`mixed-fused-attn`) adds GPU-style mixed batching to vllm-neuron. Each step runs
every running decode plus one prompt chunk, and one NKI kernel does the attention for all of them.

## Results

Hermes-3-Llama-3.1-8B on a trn2.48xlarge, TP8 (two chips), LNC2, bf16, 8192 input and 1024 output tokens.
Both versions use the same settings: 64 max sequences, 8192-token budget, the same KV cache
(607,744 tokens, room for 66 full requests, so no run is limited by KV space). "Vanilla" is the
unmodified vllm-neuron 0.32.0.1.3.0 image. Ragged is commit 570239c.

![Node output vs interactivity, ragged vs vanilla, TP8](docs/images/ragged_vs_vanilla_tp8_c1-64.png)

| Concurrency | Vanilla tok/s | Ragged tok/s | Gain | TTFT p90 ms (vanilla / ragged) | TPOT p90 ms (vanilla / ragged) | ITL p99 ms (vanilla / ragged) |
|---|---|---|---|---|---|---|
| 1 | 148.8 | 163.9 | +10.1% | 285 / 273 | 6.45 / 5.84 | 6.6 / 6.0 |
| 2 | 249.0 | 279.0 | +12.1% | 531 / 616 | 7.77 / 6.91 | 7.7 / 6.7 |
| 4 | 401.9 | 420.9 | +4.7% | 1020 / 1423 | 9.68 / 9.08 | 9.1 / 8.3 |
| 8 | 619.2 | 624.5 | +0.9% | 2004 / 1077 | 12.65 / 12.42 | 11.2 / 154.8 |
| 16 | 829.1 | 795.9 | -4.0% | 3728 / 1104 | 18.80 / 19.40 | 15.6 / 193.8 |
| 32 | 1247.3 | 1160.5 | -7.0% | 7199 / 2255 | 24.71 / 26.76 | 18.2 / 196.0 |
| 64 | 1429.6 | 1357.5 | -5.0% | 14316 / 4542 | 43.12 / 46.17 | 29.7 / 199.4 |

What the numbers show:

- **Throughput.** Ragged is faster up to 8 concurrent users (+1% to +12%) and 4% to 7% slower from 16 up.
- **Time to first token.** From 8 users up, ragged answers the first token 1.9x to 3.4x sooner,
  because new prompts no longer wait for other prompts to finish prefilling. It is slower at 2 and 4 users.
- **Worst-case token gap.** From 8 users up, ragged's p99 gap between tokens is 155 to 199 ms, against
  11 to 30 ms for vanilla. A decode token that shares a step with a 4096-token chunk waits for the
  whole step. This is the main open problem.
- **Why it loses from 16 up.** Ragged's plain decode steps are faster (median ITL 17.38 vs 17.90 ms at
  32 users), but it prefills each 8192-token prompt as two 4096-token mixed steps of about 195 ms each,
  where vanilla prefills it in one step of about 270 ms. Once prompts arrive often, that extra prefill
  time costs more than the decode savings.

An earlier run on one chip (TP4) is in `RESULTS_MIXED_LEAN.md`; there the KV cache held only 33 requests.

## How to turn it on

Set these in `neuron_config`: `mixed_batching`, `mixed_shared_projections`, `prefill_prefix_flash`,
`prefill_first_segment_flash` and `mixed_ragged_attention`, with `mixed_chunk_buckets: [4096]`.
The kernel is `vllm_neuron/functional/attention/ragged_attention.py`.

## Raw data

- Benchmark JSONs from `vllm bench serve`: `bench/final/s64tp8vanilla_*` and `bench/final/s64tp8ragged_*`
  (TP8), `bench/final/s64vanilla_*` and `bench/final/s64ragged_*` (TP4).
- Redraw the chart: `TP=8 python bench/final/plot_frontier.py OUT.png TITLE "label=glob" "label=glob"`.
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
