# vLLM XPU GGUF Plugin — System Architecture

## Overview

This document describes the high-level architecture of the `vllm-xpu-gguf-plugin`, a vLLM plugin that enables execution of **all GGUF quantization formats** on **Intel Arc Pro B60/B70** GPUs via SYCL/DPC++ kernels, achieving unprecedented inference speed through XMX matrix engine utilization.

**See [ROADMAP.md](../ROADMAP.md) for implementation phases and timeline. This complete architecture will be implemented by Phase 6.**

## System Layers

```
┌─────────────────────────────────────────────────────────────────┐
│                    vLLM Serving Framework                        │
│  (Scheduler, KV Cache Manager, Tensor Parallelism)               │
├─────────────────────────────────────────────────────────────────┤
│              Plugin Registration Layer (Python)                  │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │ Plugin Hook │  │ Weight Loader│  │ Model Architecture    │  │
│  │  Registry   │  │    (GGUF)    │  │     Tree Mapper       │  │
│  └─────────────┘  └──────────────┘  └───────────────────────┘  │
├─────────────────────────────────────────────────────────────────┤
│              PyTorch Extension Binding Layer (C++)               │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  torch.library registrations → xpu device ops              │  │
│  │  (dequantize, quantized_matmul, block_scale_apply)         │  │
│  └───────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────┤
│              SYCL / DPC++ Kernel Layer                           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │Q4_K_M    │ │Q5_K_M    │ │Q8_0      │ │Mixed-Precision   │   │
│  │Dequant   │ │Dequant   │ │Dequant   │ │Block Scaling     │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────────┘   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  XMX Matrix Engine Optimized Kernels (B60/B70)             │  │
│  └───────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────┤
│              Intel Level Zero / oneAPI Runtime                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  SYCL Queue Management · Memory Allocation · XMX Dispatch  │  │
│  └───────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────┤
│              Intel Arc Pro B60 / B70 (Xe-HPG / Battlemage)       │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  XMX Matrix Cores · 128-bit FP16 · 256-bit BF16 · 512-bit │  │
│  │  INT8 · Xe-LPG SIMD Units                                 │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Component Responsibilities

| Layer | Technology | LOC Estimate | Primary Role |
|-------|-----------|-------------|--------------|
| Python Plugin Hook | Python | ~500 | Register with vLLM plugin system |
| GGUF Weight Parser | Python | ~1,500 | Parse GGUF binary, extract metadata |
| Architecture Tree Mapper | Python | ~1,000 | Map GGUF keys → vLLM tensor names |
| PyTorch Extension Binding | C++ | ~2,000 | `torch.library` op registrations |
| SYCL Dequant Kernels | C++/SYCL | ~8,000 | Low-bit dequantization to FP16/BF16 |
| SYCL Quantized MatMul | C++/SYCL | ~5,000 | Direct quantized matrix multiplication |
| Build & Packaging | CMake/Python | ~1,000 | Wheel building, oneAPI flags |
| Tests & CI | Python/C++ | ~2,000 | Numerical parity verification |

## Data Flow

1. **Model Loading:** vLLM invokes the plugin's weight loader → GGUF binary is parsed → tensor metadata (shape, type, scale) is extracted
2. **Weight Placement:** Quantized weights are stored in XPU device memory in native GGUF layout (no host-side dequantization)
3. **Inference Dispatch:** vLLM's forward pass triggers custom SYCL kernels via PyTorch extension bindings
4. **On-the-fly Dequant:** SYCL kernels dequantize blocks on-the-fly using XMX matrix engines, applying block scaling factors
5. **Quantized MatMul:** For supported formats, direct quantized matmul bypasses dequantization entirely, computing results in reduced precision

## Key Design Decisions

- **Zero-Copy GGUF Layout:** Weights remain in GGUF block format in XPU memory; dequantization happens in-kernel
- **XMX-First Optimization:** All kernels target Intel XMX matrix cores for maximum throughput on B60/B70
- **Mixed-Precision Pipeline:** Combines dequantized FP16 paths with direct INT4/INT8 matmul paths
- **vLLM Plugin Interface Compliance:** Follows vLLM's `register_model_loader` and `register_quantization` hooks
