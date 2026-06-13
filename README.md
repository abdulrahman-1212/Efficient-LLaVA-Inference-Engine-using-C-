# 🦙 LLaVA-CPP: High-Performance CPU Inference for LLaVA

A minimalist, highly optimized, from-scratch C++ inference engine for LLaVA (Large Language-and-Vision Assistant), inspired by the elegance of `llama2.c` but engineered for modern CPU performance. 

This implementation bridges the gap between educational clarity and production-grade speed, featuring **KV caching**, **Grouped-Query Attention (GQA)**, **INT8 quantization**, and a **complete Vision Transformer (ViT) forward pass**.

---

## Key Features

- **Zero-Copy Weight Loading**: Uses `mmap` for instant, memory-efficient model loading without duplicating RAM.
- **INT8 Row-Wise Quantization**: Reduces memory bandwidth requirements by 4x compared to FP32, with near-zero accuracy loss.
- **Full KV Caching**: Achieves $O(1)$ time complexity per generated token during the autoregressive decoding phase.
- **Grouped-Query Attention (GQA)**: Native support for LLaMA-2/3 architectures, reducing KV cache memory footprint by up to 8x.
- **Complete ViT Pipeline**: Full CLIP-ViT forward pass including Patch Embedding, LayerNorm, Multi-Head Attention (without RoPE), and GELU-activated FFN.
- **AVX2/FMA Optimized**: Hand-tuned matrix multiplication kernels leveraging modern CPU SIMD instructions.

---

## Prerequisites

### System Requirements
- **OS**: Linux or macOS (Windows via WSL2 recommended).
- **Compiler**: GCC or Clang with C++11 support and AVX2/FMA instruction set support.
- **RAM**: Minimum 16GB (32GB+ recommended for 7B models in INT8).

### Python Dependencies (for weight export)
```bash
pip install torch transformers accelerate sentencepiece numpy
```

---

## Quick Start

### 1. Download Dependencies
Fetch the lightweight, single-header STB image processing libraries:
```bash
wget https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
wget https://raw.githubusercontent.com/nothings/stb/master/stb_image_resize2.h
```

### 2. Compile the Engine
Compile with aggressive optimizations and hardware-specific instruction sets enabled:
```bash
g++ -O3 -march=native -mavx2 -mfma -o llava llava.cpp
```
*(Note: If you are on an older CPU without AVX2, remove `-mavx2 -mfma` and replace the SIMD intrinsics in the code with standard loops).*

### 3. Export & Quantize Weights
Convert a Hugging Face LLaVA model (e.g., `llava-hf/llava-1.5-7b-hf`) into the custom, quantized binary format expected by the C++ engine. This script will automatically download the model if you don't have it locally.

```bash
python export_quantized.py llava-hf/llava-1.5-7b-hf weights_q8.bin
```
*This process quantizes all LLaMA and ViT weights to INT8 and saves per-row scaling factors, resulting in a file roughly 1/4th the size of the original FP16 model.*

### 4. Run Inference
Pass the binary weights and an image to the compiled executable:
```bash
./llava weights_q8.bin my_image.jpg "Describe this image in detail:"
```

---

## Architecture Overview

The inference pipeline is strictly sequential and divided into three phases:

1. **Image Preprocessing**: 
   - Loads the image via `stb_image`.
   - Resizes to the target resolution (e.g., 336x336) using `stb_image_resize2`.
   - Normalizes using CLIP's standard mean and std, converting from HWC to CHW format.
2. **Vision Encoder (ViT)**: 
   - Flattens the image into patches and applies linear projection.
   - Adds Class and Position embeddings.
   - Passes through $N$ transformer layers (LayerNorm $\rightarrow$ QKV $\rightarrow$ Attention $\rightarrow$ GELU FFN $\rightarrow$ Residual).
3. **Projector & LLM**: 
   - A 2-layer MLP projects the ViT features into the LLaMA embedding dimension.
   - The projected image tokens are prepended to the text prompt tokens.
   - The LLaMA decoder runs with RoPE, GQA, SwiGLU, and a continuously updated KV Cache.

---

## Performance & Optimization Guide

This engine is designed to be a foundation. To push it to its absolute limits and compete with state-of-the-art engines, consider the following upgrades:

| Optimization | Impact | Implementation Hint |
| :--- | :--- | :--- |
| **AVX-VNNI / AVX-512** | +4x to 8x MatMul speed | Replace the INT8 `for` loop with `_mm256_dpbusd_epi32` intrinsics. |
| **INT4 Block-wise Quantization** | +2x Memory Bandwidth savings | Implement `block_q4_0` (32 elements per 16 bytes + 1 float scale). |
| **Token Merging (ToMe)** | -75% ViT Prefill Time | Cluster and merge similar ViT patch tokens before the projector. |
| **Cache Blocking (Tiling)** | +3x Prefill Speed | Process MatMul in 32x32 tiles to maximize L1/L2 cache hits. |
| **Software Prefetching** | -30% Memory Latency | Add `__builtin_prefetch` ahead of KV cache reads in the attention loop. |

---

## Limitations & Disclaimer

- **Educational & Experimental**: This is a high-performance prototype. While it implements core production features (KV cache, quantization), it lacks the exhaustive edge-case handling, multithreading robustness, and broad hardware support of `llama.cpp`.
- **Model Compatibility**: Currently tailored for LLaVA 1.5 architectures (ViT-L/14-336px + LLaMA-2/3). Adapting to LLaVA-NeXT or other variants requires adjusting the config struct and projector logic.
- **Sampling**: The current implementation uses greedy decoding (argmax). Top-P (nucleus) or Top-K sampling can be easily added to the `logits` processing step.

---

## Contributing & Future Work

We welcome contributions! Areas of active development include:
- [ ] Implementing AVX-VNNI and ARM NEON optimized INT4 kernels.
- [ ] Adding a lock-free, work-stealing thread pool for parallel MatMul.
- [ ] Integrating Token Merging (ToMe) for the Vision Encoder.
- [ ] Adding speculative decoding support for CPU.

---

## 📜 License

This project is released under the **MIT License**. See the `LICENSE` file for details. 

*Buil for the open-source AI community.*
