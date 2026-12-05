<div align="center">

# ⚡ FlashServe-Lite

**A Mini LLM Inference Engine with Paged KV Cache, Continuous Batching, INT8/INT4 Quantization, and Speculative Decoding**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Built from scratch to understand how production LLM serving systems (vLLM, TGI, TensorRT-LLM) work under the hood.*

[Quick Start](#-quick-start) · [How It Works](#-how-it-works-pictorial-overview) · [Benchmarks](#-benchmark-results) · [Quantization](#-quantization) · [Speculative Decoding](#-speculative-decoding) · [API Reference](#-api-reference)

</div>

---

## 📋 What This Is

FlashServe-Lite is a **from-scratch LLM inference engine** in PyTorch and FastAPI that implements the core systems mechanisms behind modern serving engines:

| Technique | What It Does | Production Systems |
|---|---|---|
| **Paged KV Cache** | Virtual memory paging for attention KV tensors — eliminates memory fragmentation | vLLM, SGLang |
| **Continuous Batching** | Iteration-level scheduling that adds/removes requests mid-batch | vLLM, TGI, TensorRT-LLM |
| **INT8 / INT4 Quantization** | Weight compression via `bitsandbytes` (`LLM.int8()`, `NF4`) — up to **61.6%** peak VRAM reduction | bitsandbytes, QLoRA |
| **Speculative Decoding** | Fast draft model proposes $K$ tokens; target verifies all $K$ in one forward pass | SpecInfer, Medusa, EAGLE |
| **SSE Streaming** | OpenAI-compatible Server-Sent Events for real-time token-by-token streaming | OpenAI API, vLLM |

> **Key Results (NVIDIA RTX 3050 6 GB):**
> - **6.33$\times$ throughput speedup** (`66.92` vs. `10.57 tok/s` sequential HuggingFace `generate()`) at concurrency $N=4$ on `Qwen2.5-0.5B-Instruct` (FP16)
> - **+25.31 MB** peak VRAM delta across $8\times$ concurrency scaling ($N=1 \to N=8$)
> - **61.6% peak VRAM reduction** on `Qwen2.5-1.5B-Instruct` with `INT4 NF4` (`2,956 MB` $\to$ `1,134 MB`)
> - **68.3% draft acceptance** ($K=2$) and up to **3.80 tokens/target-call** ($K=8$) with `1.5B / 0.5B` speculative decoding

---

## 🖼️ How It Works (Pictorial Overview)

### 1. Fast LLM Serving: Sequential vs. Continuous Batching
![Fast LLM Serving: Sequential vs Continuous Batching](plots/diagram_fast_serving.png)

### 2. Virtual-Memory Paged KV Cache (`PagedKVCache`)
![Virtual-Memory Paged KV Cache](plots/diagram_paged_kv.png)

---

## 🔧 Architecture

```
                    ┌──────────────────────────────────────────┐
                    │              FastAPI Server              │
                    │  POST /v1/completions (SSE Streaming)    │
                    │  POST /api/speculative                   │
                    │  GET  /api/quantization/benchmark        │
                    │  GET  /v1/health  /v1/stats  /metrics    │
                    └─────────────────┬────────────────────────┘
                                      │
                    ┌─────────────────▼────────────────────────┐
                    │     Continuous Batching Scheduler        │
                    │                                          │
                    │  ┌──────────┐    ┌───────────────────┐   │
                    │  │ Waiting  │───▶│  Running Batch    │   │
                    │  │  Queue   │    │ (iteration-level) │   │
                    │  └──────────┘    └────────┬──────────┘   │
                    └──────────────────────────┬───────────────┘
                                               │
                    ┌──────────────────────────▼───────────────┐
                    │          Inference Engine                │
                    │                                          │
                    │  ┌──────────┐    ┌───────────────────┐   │
                    │  │ Prefill  │    │  Batched Decode   │   │
                    │  │ (prompt) │    │ (DynamicCache)    │   │
                    │  └──────────┘    └───────────────────┘   │
                    │                                          │
                    │  ┌──────────────────────────────────┐    │
                    │  │  Quantization: FP16 / INT8 / INT4│    │
                    │  └──────────────────────────────────┘    │
                    └──────────────────────────┬───────────────┘
                                               │
                    ┌──────────────────────────▼───────────────┐
                    │           Paged KV Cache                 │
                    │                                          │
                    │  ┌─────┬─────┬─────┬─────┬─────┐         │
                    │  │ B0  │ B1  │ B2  │ ... │ Bn  │ Pool    │
                    │  └──┬──┴──┬──┴─────┴─────┴─────┘         │
                    │     │     │                              │
                    │  Seq 0   Seq 1  (block tables)           │
                    └──────────────────────────────────────────┘
```

### Core Components

| Component | File | Description |
|---|---|---|
| `EngineConfig` | [`config.py`](flashserve/config.py) | Central configuration for model, KV cache, scheduler, quantization, and server |
| `Sequence` | [`sequence.py`](flashserve/sequence.py) | Request lifecycle state machine with timing instrumentation |
| `PagedKVCache` | [`kv_cache.py`](flashserve/kv_cache.py) | Virtual-memory 6D GPU block pool with `scatter`/`gather` operations |
| `InferenceEngine` | [`engine.py`](flashserve/engine.py) | Model execution with prefill and left-padded batched decode pipelines |
| `ContinuousBatchingScheduler` | [`scheduler.py`](flashserve/scheduler.py) | 4-phase iteration-level scheduler (`Evict`, `Promote & Prefill`, `Decode`, `Dispatch`) |
| `QuantizationConfig` | [`quantization.py`](flashserve/quantization.py) | `bitsandbytes` FP16 / INT8 / INT4 (`NF4`) loading configuration |
| `SpeculativeDecoder` | [`speculative.py`](flashserve/speculative.py) | Standalone draft-then-verify speculative decoding engine |
| `sample_token` | [`sampling.py`](flashserve/sampling.py) | Greedy (`T=0`), top-$k$, nucleus (`top-p`), and NaN/Inf logit guard |
| FastAPI Server | [`server.py`](flashserve/server.py) | OpenAI-compatible SSE gateway, Prometheus `/metrics`, and 3-tab React UI |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 3050 6 GB Laptop GPU)
- ~3 GB free VRAM for `Qwen2.5-0.5B-Instruct` FP16 serving (weights + 8,000-block KV pool)

### Installation

```bash
git clone https://github.com/Vineetiitg/flashserve-lite.git
cd flashserve-lite

pip install -r requirements.txt
```

### Run Standalone CLI Demos (No Server Needed)

```bash
# 1. Core serving engine demo (PagedKVCache + ContinuousBatchingScheduler)
python demo.py
python demo.py --prompt "Explain transformers in 3 sentences" --max-tokens 128

# 2. Speculative decoding visualizer (1.5B target + 0.5B draft)
python demo_speculative.py --target-model Qwen/Qwen2.5-1.5B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct --k 4 --max-tokens 32

# 3. Pure-PyTorch quantization profiler & memory matrix
python demo_quantization.py
```

### Start the Server & Web UI

```bash
# Launch with default settings (FP16) — recommended form on Windows as well as Linux
python -m uvicorn flashserve.server:app --host 0.0.0.0 --port 8000

# Optional: use cached local HuggingFace models without network lookup
# HF_HUB_OFFLINE=1 python -m uvicorn flashserve.server:app --host 0.0.0.0 --port 8000

# Open the Web UI → http://localhost:8000
```

### Send an API Request

```bash
# Streaming (SSE)
curl -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The future of AI is", "max_tokens": 100, "stream": true}'

# Non-streaming
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello world", "max_tokens": 50, "stream": false}'
```

---

## 🖥️ Web UI

FlashServe-Lite ships with an embedded React 18 dark-mode playground at `http://localhost:8000` with three tabs:

1. **⚡ Serving & Continuous Batching:** Real-time SSE token streaming, configurable sampling (`temperature`, `top_k`, `top_p`, `max_tokens`), and live telemetry (`running_sequences`, `waiting_requests`, KV block utilization, GPU VRAM).
2. **🔮 Speculative Decoding Lab:** Interactive draft-and-verify runner streaming step-by-step acceptance counts, bonus tokens, and tokens/target-call via `POST /api/speculative`.
3. **⚖️ Quantization Profiler:** Live GPU tensor quantization MSE/cosine fidelity benchmark and precision memory matrix via `GET /api/quantization/benchmark`.

![FlashServe-Lite Live Web UI Demo](plots/demo_web_ui.jpg)

---

## 📊 Benchmark Results

Benchmarked on **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB)** with **`Qwen/Qwen2.5-0.5B-Instruct`** in FP16 (`64` generated tokens/request, `T=0.0`, `repetition_penalty=1.0`, raw data in [`plots/benchmark_results.json`](plots/benchmark_results.json)).

### Throughput vs. Concurrency (vs. Sequential HuggingFace)

| Concurrency $N$ | HF Sequential (tok/s) | FlashServe-Lite (tok/s) | Speedup | HF Wall Time (s) | FS Wall Time (s) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 7.24 | 6.41 | 0.89$\times$ | 8.84 | 9.99 |
| 2 | 7.74 | 11.94 | **1.54$\times$** | 16.54 | 10.72 |
| 4 | 10.57 | **66.92** | **6.33$\times$** | 24.22 | **3.83** |
| 8 | 20.45 | 45.38 | **2.22$\times$** | 25.03 | 11.28 |

> **Why slower at $N=1$?** Gathering non-contiguous blocks into a `DynamicCache` via `torch.cat()` in Python adds per-step copy overhead without batch amortization. Once sequences overlap ($N \ge 2$), reading model weights once per batched decode pass yields up to **6.33$\times$ speedup** at $N=4$.

### Streaming Latency Percentiles (FlashServe-Lite)

| Concurrency $N$ | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p95 (ms) |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 319.49 | 319.49 | 151.83 | 203.25 |
| 2 | 506.97 | 506.97 | 158.73 | 207.63 |
| 4 | **257.00** | **257.00** | **56.16** | **68.88** |
| 8 | 1536.47 | 1544.10 | 130.28 | 289.24 |

### Peak CUDA Memory Usage

| Concurrency $N$ | HF Sequential Peak VRAM (MB) | FlashServe-Lite Peak VRAM (MB) |
|:---:|:---:|:---:|
| 1 | 952.91 | 2,453.80 |
| 2 | 953.25 | 2,455.32 |
| 4 | 953.25 | 2,459.01 |
| 8 | 954.40 | 2,479.11 |

FlashServe-Lite pre-allocates its 8,000-block KV pool (~1.50 GB) on top of the FP16 model weights (~953 MB), then adds only **25.31 MB** across an $8\times$ jump in concurrent streams.

<p align="center">
  <img src="plots/summary_dashboard.png" alt="FlashServe-Lite Benchmark Dashboard" width="95%" />
</p>

---

## ⚙️ Quantization

![Weight Quantization: Precision vs. VRAM Trade-off](plots/diagram_quantization.png)

Quantized inference (`INT8` via `LLM.int8()` and `INT4` via `NF4` with double quantization) was benchmarked on the **RTX 3050 6 GB** inside a Linux CUDA container (`bitsandbytes` native CUDA DLLs are blocked by Windows Application Control on the host OS, so Docker/Linux is used for INT8/INT4 runs).

### Measured `Qwen/Qwen2.5-0.5B-Instruct` ([`plots/quantization_results.json`](plots/quantization_results.json))

| Mode | Model Memory (MB) | Peak VRAM (MB) | Peak VRAM Savings | Throughput (tok/s) | Load Time (s) |
|:---:|---:|---:|---:|---:|---:|
| **FP16** | 942.32 | 952.80 | Baseline | **35.05** | 3.48 |
| **INT8 (`LLM.int8()`)** | 610.36 | 625.22 | **-34.4%** | 4.77 | 9.22 |
| **INT4 (`NF4`)** | 444.55 | 452.46 | **-52.5%** | 19.26 | 6.06 |

### Measured `Qwen/Qwen2.5-1.5B-Instruct` ([`plots/quantization_results_1.5b.json`](plots/quantization_results_1.5b.json))

| Mode | Model Memory (MB) | Peak VRAM (MB) | Peak VRAM Savings | Throughput (tok/s) | Load Time (s) |
|:---:|---:|---:|---:|---:|---:|
| **FP16** | 2,944.40 | 2,956.06 | Baseline | **26.99** | 8.66 |
| **INT8 (`LLM.int8()`)** | 1,705.49 | 1,752.72 | **-40.7%** | 4.12 | 26.60 |
| **INT4 (`NF4`)** | 1,108.68 | 1,133.84 | **-61.6%** | 16.05 | 21.33 |

> **Key takeaway:** On consumer GPUs at `batch=1`, **`INT4 NF4`** cuts `1.5B` peak VRAM by **61.6%** (saving 1.82 GB) while running **3.9$\times$ faster than `LLM.int8()`**, whereas `LLM.int8()` incurs heavy mixed-precision `MatMul8bitLt` casting overhead.

```bash
# Run quantization benchmark (FP16/INT8/INT4 on Linux/Docker with NVIDIA GPU)
python -m benchmarks.bench_quantized --model Qwen/Qwen2.5-1.5B-Instruct --output plots/quantization_results_1.5b.json
```

---

## 🔮 Speculative Decoding

![Speculative Decoding: Draft-and-Verify Pipeline](plots/diagram_speculative_decoding.png)

`SpeculativeDecoder` uses a lightweight draft model (`Qwen/Qwen2.5-0.5B-Instruct`) to propose $K$ candidate tokens, then verifies all $K$ positions in one parallel forward pass of the target model (`Qwen/Qwen2.5-1.5B-Instruct`) using greedy matching or rejection sampling.

### Measured `Qwen2.5-1.5B` (Target) + `Qwen2.5-0.5B` (Draft) on RTX 3050 ([`plots/speculative_results.json`](plots/speculative_results.json))

| Configuration | Acceptance Rate | Tokens / Target Call | Throughput (tok/s) | Speedup vs. Standard | Peak VRAM (MB) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Standard AR (`1.5B`, `use_cache=True`)** | — | 1.00 | **21.84** | 1.00$\times$ | 2,956.71 |
| **Speculative ($K=2$)** | **68.3%** | 2.37 | 19.95 | 0.91$\times$ | 3,941.04 |
| **Speculative ($K=4$)** | 52.2% | 3.06 | 12.37 | 0.57$\times$ | 3,942.49 |
| **Speculative ($K=6$)** | 43.3% | 3.53 | 13.30 | 0.61$\times$ | 3,944.49 |
| **Speculative ($K=8$)** | 36.3% | **3.80** | 11.74 | 0.54$\times$ | 3,946.23 |

> **Why does `tokens/target_call` reach 3.80$\times$ while wall-clock throughput is 0.54$\times$–0.91$\times$?**  
> Two transparent reasons: (1) standalone `SpeculativeDecoder` runs with `use_cache=False` (recomputing full prompt KV every step), whereas HuggingFace's baseline uses `use_cache=True`; (2) a `0.5B` draft is only ~3$\times$ smaller than a `1.5B` target, whereas production speculative decoding pairs much smaller drafts with `7B+` targets.

```bash
python -m benchmarks.bench_speculative --target-model Qwen/Qwen2.5-1.5B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct --local-files-only
```

---

## 📡 API Reference

### `POST /v1/completions`
OpenAI-compatible text completion endpoint (`stream: true` for SSE or `false` for JSON).

```json
{
  "prompt": "The meaning of life is",
  "max_tokens": 256,
  "temperature": 0.0,
  "top_p": 0.9,
  "top_k": 50,
  "stream": true
}
```

### `POST /api/speculative`
Streams step-by-step draft-and-verify speculative decoding events via SSE (`target_model`, `draft_model`, `k`, `max_tokens`, `prompt`).

### `GET /api/quantization/benchmark`
Runs live pure-PyTorch tensor quantization (`FP16`, `INT8`, `INT4`) on a simulated attention projection matrix (`?layer_dim=1536`) and returns MSE, cosine similarity, and precision footprint metadata.

### `GET /v1/health` · `GET /v1/stats` · `GET /v1/models` · `GET /metrics` · `GET /`
Health probe, live scheduler/KV cache telemetry JSON, loaded model info, Prometheus OpenMetrics endpoint, and embedded React UI.

---

## 🧪 Testing

```bash
# Run full suite (8/8 tests passing on RTX 3050 CUDA)
HF_HUB_OFFLINE=1 python -m pytest tests/ -v

# Individual test suites
python -m pytest tests/test_kv_cache.py -v        # Block allocation, scatter-gather roundtrip
python -m pytest tests/test_scheduler.py -v       # Request queuing, eviction-promotion
python -m pytest tests/test_engine.py -v          # Prefill-decode integration
HF_HUB_OFFLINE=1 python -m pytest tests/test_correctness.py -v  # Greedy equivalence vs HF generate()
```

---

## 📁 Project Structure

```
flashserve-lite/
├── flashserve/                       # Core engine
│   ├── config.py                     # Central configuration
│   ├── sequence.py                   # Request state machine
│   ├── kv_cache.py                   # Paged KV cache (virtual memory)
│   ├── engine.py                     # Prefill & batched decode
│   ├── scheduler.py                  # 4-phase continuous batching scheduler
│   ├── quantization.py               # bitsandbytes INT8/INT4 loading utilities
│   ├── speculative.py                # Standalone speculative decoding engine
│   ├── sampling.py                   # Greedy, top-k, top-p sampling + NaN guard
│   └── server.py                     # FastAPI SSE server + Prometheus metrics
├── web/                              # 3-tab React 18 web UI
│   ├── index.html
│   └── static/
│       ├── style.css
│       └── app.jsx
├── tests/                            # Pytest suite (8/8 passing)
│   ├── test_kv_cache.py
│   ├── test_scheduler.py
│   ├── test_engine.py
│   └── test_correctness.py
├── benchmarks/                       # Automated benchmark suite
│   ├── workload.py                   # Short/medium/long prompt suite
│   ├── metrics.py                    # TTFT/ITL/throughput calculations
│   ├── bench_hf_baseline.py          # Sequential HuggingFace baseline
│   ├── bench_flashserve.py           # Async FlashServe-Lite benchmark
│   ├── bench_quantized.py            # FP16/INT8/INT4 benchmark
│   ├── bench_speculative.py          # Speculative decoding benchmark
│   ├── bench_vllm.py                 # Optional vLLM comparison (Linux)
│   └── run_all.py                    # Master orchestrator + chart generator
├── plots/                            # Charts, diagrams & raw benchmark JSONs
│   ├── benchmark_results.json
│   ├── quantization_results.json
│   ├── quantization_results_1.5b.json
│   ├── speculative_results.json
│   ├── diagram_fast_serving.png
│   ├── diagram_paged_kv.png
│   ├── diagram_speculative_decoding.png
│   ├── diagram_quantization.png
│   ├── demo_web_ui.jpg
│   └── summary_dashboard.png
├── demo.py                           # Core engine CLI demo
├── demo_speculative.py               # Speculative decoding CLI visualizer
├── demo_quantization.py              # Tensor quantization CLI profiler
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── LICENSE
```

---

## 🐳 Docker

```bash
# Build & run full server with GPU access
docker compose build
docker compose up

# Run quantization benchmark inside GPU container (with repo & HF cache mounted)
docker run --rm --gpus all \
  -v "$PWD:/app" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /app -e HF_HUB_OFFLINE=1 <image> \
  python3 -m benchmarks.bench_quantized --model Qwen/Qwen2.5-1.5B-Instruct --output plots/quantization_results_1.5b.json --local-files-only
```

---

## 🔬 Design Decisions & Trade-offs

| Decision | Rationale |
|---|---|
| **Python-level scatter/gather** instead of custom CUDA kernels | Prioritizes algorithmic transparency and native Windows portability over single-stream speed; leaves fused Triton/CUDA PagedAttention as a clear drop-in upgrade. |
| **Pre-allocated contiguous KV pool** | Single `torch.zeros()` allocation at startup keeps VRAM flat (+25.31 MB from $N=1 \to N=8$) and avoids allocator fragmentation. |
| **Block size = 16 tokens** | Balances internal tail fragmentation against block-table lookup overhead (same default as vLLM). |
| **Left-padding for batched decode** | Interoperates cleanly with HuggingFace `DynamicCache` attention masks and `position_ids`. |
| **Standalone `SpeculativeDecoder`** | Demonstrates draft-and-verify mechanics (`1.5B` + `0.5B`) cleanly over SSE (`use_cache=False`) separately from the paged scheduler. |
| **`bitsandbytes` INT8/INT4 loaders** | Works with standard HuggingFace checkpoints; evaluated on RTX 3050 via CUDA Docker (`NF4` cuts `1.5B` peak VRAM by 61.6%). |

---

## 📚 References

- [vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
- [QLoRA: Efficient Finetuning of Quantized Language Models](https://arxiv.org/abs/2305.14314)

---

## License

[MIT](LICENSE)
