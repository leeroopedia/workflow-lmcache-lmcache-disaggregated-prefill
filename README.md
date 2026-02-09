# LMCache Disaggregated Prefill

> Separate LLM prefill and decode phases across dedicated GPU pools using NIXL for high-performance KV cache transfer, enabling independent scaling and optimized GPU utilization.

## Overview

### What is this?

Disaggregated prefill splits the two phases of LLM inference — prompt processing (prefill) and token generation (decode) — onto separate GPU instances. A proxy server routes incoming requests to prefiller GPUs, which compute the KV cache for the prompt. The KV cache is then transferred to a decoder GPU via NIXL (NVIDIA Inference Extension Library), and the decoder generates the output. This lets you scale each phase independently based on your workload.

### Why use this?

In standard LLM serving, prefill and decode share the same GPU. Prefill is compute-bound (processing long prompts), while decode is memory-bandwidth-bound (generating tokens one at a time). When they share resources, neither phase runs at peak efficiency. Disaggregation lets you:

- Allocate more GPUs to whichever phase is the bottleneck
- Optimize each GPU pool's batch size and memory independently
- Reduce time-to-first-token (TTFT) for long-context workloads
- Scale prefill and decode capacity independently in production

### When to use this?

This workflow is the right choice when:

- You are serving LLMs at scale with long prompts (RAG, document summarization, long-context QA)
- Prefill latency is your primary bottleneck
- You have at least 2 GPUs available and want to maximize throughput
- You need independent horizontal scaling of prefill vs. decode capacity

**Example use cases:**
- Long-context RAG pipelines where prefill dominates latency
- Document summarization services processing multi-page inputs
- Production LLM deployments needing independent autoscaling of prefill and decode
- Multi-turn chat applications where session affinity reduces redundant computation

---

## Quick Start

### Prerequisites

- **Python** 3.10+
- **GPUs**: Minimum 2 NVIDIA GPUs (1 for prefill, 1 for decode)
- **NIXL**: NVIDIA Inference Extension Library ([installation guide](https://github.com/ai-dynamo/nixl))
- **HuggingFace token**: For model access (`export HF_TOKEN=hf_...`)
- **Model**: Default is `meta-llama/Llama-3.1-8B-Instruct` (requires HF access approval)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lmcache-lmcache-disaggregated-prefill.git
cd workflow-lmcache-lmcache-disaggregated-prefill
pip install -r requirements.txt
```

NIXL must be installed separately following the [NIXL installation guide](https://github.com/ai-dynamo/nixl).

### Basic Usage (1 Prefiller, 1 Decoder)

```bash
# Set your HuggingFace token
export HF_TOKEN=hf_your_token_here

# Validate the environment
python scripts/validate_env.py

# Launch the full pipeline (proxy + decoder + prefiller)
python scripts/run_1p1d.py
```

Once all servers are ready, send a test request:

```bash
python scripts/send_request.py --prompt "Explain how KV caching works in transformers"
```

Or use curl directly:

```bash
curl http://localhost:9100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50
  }'
```

---

## Project Structure

```
workflow-lmcache-lmcache-disaggregated-prefill/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── 1p1d/                  # Single prefiller, single decoder configs
│   │   ├── prefiller.yaml     # LMCache config for prefiller (KV sender)
│   │   └── decoder.yaml       # LMCache config for decoder (KV receiver)
│   └── xpyd/                  # Multi-instance configs
│       ├── prefiller.yaml
│       └── decoder.yaml
├── src/
│   ├── __init__.py
│   ├── proxy/
│   │   ├── __init__.py
│   │   └── server.py          # FastAPI proxy coordinating prefill-decode pipeline
│   ├── launcher/
│   │   ├── __init__.py
│   │   └── vllm_launcher.py   # vLLM instance management (launch, health, shutdown)
│   └── validation/
│       ├── __init__.py
│       └── checks.py          # Environment prerequisite checks
└── scripts/
    ├── run_1p1d.py            # Main entry: launch 1-prefiller/1-decoder pipeline
    ├── run_xpyd.py            # Launch multi-instance pipeline (xP-yD)
    ├── launch_proxy.py        # Launch proxy server standalone
    ├── launch_vllm.py         # Launch a single vLLM instance
    ├── validate_env.py        # Run prerequisite checks
    └── send_request.py        # Send test requests to the proxy
```

**Why this structure?**

This is an inference/serving workflow with three distinct concerns: the proxy server (request routing and coordination), the vLLM instance launcher (process lifecycle management), and environment validation. The `config/` directory separates deployment topologies (1p1d vs. xpyd), while `scripts/` provides multiple entry points from full orchestration (`run_1p1d.py`) down to individual components (`launch_proxy.py`, `launch_vllm.py`).

---

## Configuration

### Prefiller Config (`config/1p1d/prefiller.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `local_cpu` | Enable CPU-side caching (disabled for NIXL transfers) | `False` |
| `enable_pd` | Enable prefill-decode disaggregation mode | `True` |
| `transfer_channel` | Transfer mechanism for KV caches | `"nixl"` |
| `pd_role` | Role of this instance in the PD pipeline | `"sender"` |
| `pd_proxy_host` | Hostname of the ZMQ proxy for notifications | `"localhost"` |
| `pd_proxy_port` | Port of the ZMQ proxy for notifications | `7500` |
| `pd_buffer_size` | NIXL buffer size in bytes | `1073741824` (1 GB) |
| `pd_buffer_device` | Device for NIXL buffer allocation | `"cuda"` |
| `nixl_backends` | NIXL transport backends | `[UCX]` |

### Decoder Config (`config/1p1d/decoder.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pd_role` | Role of this instance in the PD pipeline | `"receiver"` |
| `pd_peer_host` | Hostname of the peer (prefiller) | `"localhost"` |
| `pd_peer_init_port` | NIXL initialization port | `7300` |
| `pd_peer_alloc_port` | NIXL allocation port | `7400` |
| `pd_buffer_size` | NIXL buffer size (larger than prefiller for accumulation) | `2147483648` (2 GB) |

### Proxy Server Ports

| Port | Purpose |
|------|---------|
| `9100` | Proxy API endpoint (clients connect here) |
| `7100` | Prefiller vLLM serving port |
| `7200` | Decoder vLLM serving port |
| `7300` | NIXL init port (decoder) |
| `7400` | NIXL alloc port (decoder) |
| `7500` | ZMQ notification port (prefiller → proxy) |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1: Validate Prerequisites**

```bash
python scripts/validate_env.py --min-gpus 2
```

This checks for: 2+ NVIDIA GPUs, valid `HF_TOKEN`, and required Python packages (`lmcache`, `nixl`, `vllm`, `zmq`, `httpx`).

**Step 2: Launch the 1P1D Pipeline**

```bash
python scripts/run_1p1d.py --model meta-llama/Llama-3.1-8B-Instruct
```

This launches, in order:
1. Proxy server (port 9100)
2. Decoder instance (GPU 1, port 7200)
3. Prefiller instance (GPU 0, port 7100)

The decoder starts before the prefiller so it is ready to receive KV caches.

**Step 3: Send Requests**

```bash
# Chat completions
python scripts/send_request.py --endpoint chat --prompt "Hello, world!"

# Text completions
python scripts/send_request.py --endpoint completions --prompt "The meaning of life is"
```

**Step 4: Shutdown**

Press `Ctrl-C` in the terminal running `run_1p1d.py`. All processes are terminated gracefully.

### Multi-Instance Deployment (xP-yD)

For higher throughput, scale to multiple prefillers and decoders:

```bash
# 2 prefillers + 2 decoders (requires 4 GPUs)
python scripts/run_xpyd.py --num-prefillers 2 --num-decoders 2

# 3 prefillers + 1 decoder (prefill-heavy workload, requires 4 GPUs)
python scripts/run_xpyd.py --num-prefillers 3 --num-decoders 1
```

### Launching Components Individually

For custom deployments or debugging, launch each component separately:

```bash
# Terminal 1: Proxy
python scripts/launch_proxy.py --port 9100 --prefiller-port 7100 --decoder-port 7200

# Terminal 2: Decoder
python scripts/launch_vllm.py decoder --config config/1p1d/decoder.yaml --port 7200 --gpu-device 1

# Terminal 3: Prefiller
python scripts/launch_vllm.py prefiller --config config/1p1d/prefiller.yaml --port 7100 --gpu-device 0
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--model MODEL` | Use a different HuggingFace model |
| `--skip-validation` | Skip GPU and package checks |
| `--prefiller-gpu N` | Assign prefiller to a specific GPU |
| `--decoder-gpu N` | Assign decoder to a specific GPU |
| `--proxy-port PORT` | Change the proxy listen port |

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | HuggingFace authentication token |
| `PYTHONHASHSEED=0` | Required for consistent KV cache hashing across processes (set automatically) |
| `CLIENT_BOUND=true` | Enable session-bound client routing in the proxy |
| `CLIENT_BOUND_KEY` | HTTP header name for session affinity (default: `session-id`) |

---

## Architecture

```
                                 ┌─────────────────┐
                                 │   Proxy Server   │
                                 │   (Port 9100)    │
                                 └───────┬─────────┘
                                         │
                           ┌─────────────┼─────────────┐
                           │ tokenize    │ tokenize     │
                           ▼             ▼              ▼
                    ┌──────────┐  ┌──────────┐   ┌──────────┐
                    │Prefiller │  │Prefiller │   │Prefiller │
                    │  GPU 0   │  │  GPU 2   │   │  GPU N   │
                    └────┬─────┘  └────┬─────┘   └────┬─────┘
                         │ NIXL        │ NIXL         │ NIXL
                         │ KV xfer     │ KV xfer      │ KV xfer
                         ▼             ▼              ▼
                    ┌──────────┐  ┌──────────┐   ┌──────────┐
                    │ Decoder  │  │ Decoder  │   │ Decoder  │
                    │  GPU 1   │  │  GPU 3   │   │  GPU M   │
                    └──────────┘  └──────────┘   └──────────┘
```

**Request flow:**
1. Client sends OpenAI-compatible request to the proxy
2. Proxy tokenizes input via any vLLM instance
3. Proxy forwards tokenized prompt to a prefiller (round-robin)
4. Prefiller computes the KV cache and transfers it to the decoder via NIXL
5. Prefiller sends ZMQ notification to proxy: "KV transfer complete"
6. Proxy streams the decode response from the decoder back to the client

---

## References

- [LMCache Repository](https://github.com/LMCache/LMCache) - Source implementation
- [LMCache Documentation](https://docs.lmcache.ai) - Official docs
- [Disaggregated Prefill Quickstart](https://docs.lmcache.ai/getting_started/quickstart/disaggregated_prefill) - Getting started guide
- [NIXL Disaggregated Prefill](https://docs.lmcache.ai/disaggregated_prefill/nixl/1p1d) - NIXL-specific deployment guide
- [NIXL (NVIDIA Inference Extension Library)](https://github.com/ai-dynamo/nixl) - High-performance data transfer library
- [vLLM](https://github.com/vllm-project/vllm) - LLM serving engine

---

## License

This workflow is based on the [LMCache](https://github.com/LMCache/LMCache) project, licensed under the Apache License 2.0.
