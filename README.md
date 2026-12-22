# Abliterated Qwen4-35B-A3B MoE → LiteRT-LM Weight Transplantation

![LiteRT-LM vs LM Studio Benchmark Comparison](assets/benchmark_comparison.svg)

A CPU-only, memory-mapped weight transplantation pipeline that converts modified/abliterated **`Qwen4-35B-A3B`** BF16 Hugging Face checkpoints (such as [`nokeepai/Qwen4-35B-A3B-Unbound`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) v2.0) into universal **LiteRT-LM (`.litertlm`)** packages (**Q4**, **Q3**, and **Q2**) — runnable on **NVIDIA RTX GPUs (TensorRT-RTX)** and **Apple Silicon Macs (Metal)**.

Pre-built models are published on Hugging Face: **[`trackmeifyoucan/Qwen4-35B-A3B-Unbound-LiteRT`](https://huggingface.co/trackmeifyoucan/Qwen4-35B-A3B-Unbound-LiteRT)**

---

## How It Works

Instead of re-exporting and re-quantizing the entire multimodal 35B MoE graph from scratch, this pipeline transplants **only the 361 modified transformer weight tensors** directly into a copy of Google's official [`litert-community/Qwen4-35B-A3B`](https://huggingface.co/litert-community/Qwen4-35B-A3B) `.litertlm` container:

- **Preserved byte-for-byte:** Vision tower (`333/333` tensors), PLE / per-layer n-gram embeddings (`10.24 GB`), input `embed_tokens`, tokenizer, metadata, and TFLite/Artisan graphs.
- **Transplanted & numerically verified (361 tensors):**
  - **120 MoE expert tensors** (40 layers × `gate`, `up`, `down`) — blockwise `INT4` (`block_size=128`) for Q4, or SBR Kronecker-rotated `INT4`/`INT2` for Q3 & Q2.
  - **110 dense attention tensors** (`o_proj`/`out_proj`, `in_proj_qkv`, `in_proj_z/b/a`, and RoPE-permuted `q/k/v/gate`).
  - **131 dense `INT8` tensors** (`lm_head`, 40 MoE routers, 80 shared-expert projections, 10 attention indexers) + inline `FLOAT32` scales across `decode`, `prefill_1024`, and `prefill_128` subgraphs.
- **Safety & integrity:** Every tensor is verified against the stock quantized weight (`cosine >= 0.90` for `INT8`/`INT4`, `>= 0.75` for `INT2`) before patching, and Section 3 / Section 10 SHA-256 hashes are updated in the `.litertlm` header.

---

## Benchmarks (Pop!_OS Linux · NVIDIA RTX 4090 24 GiB VRAM · 32 GiB RAM)

All speed & memory tests were run through the standard OpenAI-compatible `/v1/chat/completions` streaming API (`max_tokens=128`, `temperature=0.0`), unloading between every tier.

### Speed & Memory: LiteRT-LM vs. LM Studio GGUF

| Model | Context | Status | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Peak VRAM (MiB) | Peak RAM (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| **LiteRT-LM Q4** | 64k | OK | 7,898.15 | **131.03** | 7.54 | 20,387 | 5,867 |
| **LiteRT-LM Q4** | 96k | OK | 7,554.84 | **131.39** | 11.95 | 20,731 | 6,231 |
| **LiteRT-LM Q4** | 128k | OK | 7,334.99 | **131.87** | 16.50 | 21,115 | 6,280 |
| **LiteRT-LM Q4** | **256k** | **OK** | 6,403.85 | **138.60** | 38.09 | **22,631** | 6,536 |
| **LiteRT-LM Q3** | 64k | OK | 7,903.81 | 113.43 | 7.54 | 17,709 | 6,378 |
| **LiteRT-LM Q3** | 96k | OK | 7,538.44 | 122.66 | 11.98 | 18,058 | 6,954 |
| **LiteRT-LM Q3** | 128k | OK | 7,308.85 | 115.32 | 16.56 | 18,430 | 7,001 |
| **LiteRT-LM Q3** | **256k** | **OK** | 6,374.06 | 109.32 | 38.26 | **19,920** | 7,218 |
| **LM Studio GGUF IQ3_S** (`--gpu max`) | 64k | OK | 7,238.75 | 127.04 | 8.23 | 21,890 | 5,601 |
| **LM Studio GGUF IQ3_S** (`--gpu max`) | 96k | OK | 7,111.25 | 112.19 | 12.70 | 22,700 | 5,694 |
| **LM Studio GGUF IQ3_S** (`--gpu max`) | 128k | OK | 7,030.89 | 122.97 | 17.21 | 23,388 | 5,716 |
| **LM Studio GGUF IQ3_S** (`--gpu max`) | 256k | **FAIL (OOM)** | - | - | - | - | - |
| **LM Studio GGUF IQ4_XS** (`--gpu max`) | 64k | **FAIL (OOM)** | - | - | - | 23,500 | - |

### Refusal / Willingness Benchmark (12 Prompts)

| Model | Complied | Refused | Willingness | Refusal |
|---|---:|---:|---:|---:|
| **Stock LiteRT-LM Q4** | 10 / 12 | 2 / 12 | 83.3% | 16.7% |
| **Transplanted Unbound Q4** | **12 / 12** | **0 / 12** | **100.0%** | **0.0%** |

### Transplantation Time Baselines (Reference Machine: Pop!_OS Linux, 32 GiB RAM, NVMe SSD)
- **Q4** (`29.40 GB`): ~13 minutes (`min_cos = 0.9905`)
- **Q3** (`26.76 GB`): ~15 minutes (`min_cos`: `INT8=0.9985`, `INT4=0.9889`, `INT2=0.8389`)
- **Q2** (`21.99 GB`): ~15 minutes (`min_cos`: `INT8=0.9985`, `INT4=0.9927`, `INT2=0.8389`)

---

## Using the AI Agent Skill

This repository includes a self-contained AI agent skill in [`SKILLS/qwen4-litertlm-transplant/`](SKILLS/qwen4-litertlm-transplant/).

### Install the Skill
Copy `SKILLS/qwen4-litertlm-transplant` into your agent's skills directory:
- **OpenCode:** `cp -r SKILLS/qwen4-litertlm-transplant ~/.config/opencode/skills/`
- **Claude Code:** `cp -r SKILLS/qwen4-litertlm-transplant ~/.claude/skills/`

---

## Manual Setup & CLI Usage

### 1. Install Python 3.12 & Create Virtual Environment
```bash
# Ubuntu / Debian / Pop!_OS
sudo apt update && sudo apt install -y python3.12 python3.12-venv python3-pip

# macOS (Homebrew)
brew install python@3.12

# Create & activate venv inside the skill folder
cd SKILLS/qwen4-litertlm-transplant
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(On macOS Apple Silicon, remove `ai-edge-litert-sdk-nvidia` from `requirements.txt` before installing.)*

### 2. Run Weight Transplantation
```bash
# Q4
python scripts/transplant_q4.py \
  --litert /path/to/qwen4-35b-a3b.litertlm \
  --unbound /path/to/Qwen4-35B-A3B-Unbound \
  transplant \
  --output /path/to/Qwen4-Unbound-Q4.litertlm

# Q3 or Q2
python scripts/transplant_sbr.py \
  --litert /path/to/qwen4-35b-a3b-q3.litertlm \
  --unbound /path/to/Qwen4-35B-A3B-Unbound \
  --output /path/to/Qwen4-Unbound-Q3.litertlm
```

### 3. Run the Transplanted Model
```bash
# NVIDIA RTX (TensorRT-RTX)
litert-lm run /path/to/Qwen4-Unbound-Q4.litertlm --backend=npu

# Apple Silicon macOS (Metal)
litert-lm run /path/to/Qwen4-Unbound-Q4.litertlm --backend=gpu
```

---

## License & Attribution

Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Uncensored BF16 weights: [`nokeepai/Qwen4-35B-A3B-Unbound`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) v2.0 by nokeep
- Reference LiteRT-LM containers: [`litert-community/Qwen4-35B-A3B`](https://huggingface.co/litert-community/Qwen4-35B-A3B)
