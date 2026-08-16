# SYCL / DPC++ Kernel Implementation Guide

This document details the SYCL kernel architecture for dequantization and quantized matrix multiplication on Intel Arc Pro B60/B70.

**See [ROADMAP.md](../ROADMAP.md) for Phase 1 (SYCL Kernel Development) covering all 24 kernels and timeline.**

## Kernel Architecture Overview

```
src/sycl/
├── kernels/
│   ├── dequant/
│   │   ├── dequant_q4_0.sycl          # Q4_0 block dequantization
│   │   ├── dequant_q4_1.sycl          # Q4_1 block dequantization
│   │   ├── dequant_q5_0.sycl          # Q5_0 block dequantization
│   │   ├── dequant_q5_1.sycl          # Q5_1 block dequantization
│   │   ├── dequant_q8_0.sycl          # Q8_0 block dequantization
│   │   ├── dequant_q8_1.sycl          # Q8_1 block dequantization
│   │   ├── dequant_q2_k.sycl          # Q2_K mixed-precision dequant
│   │   ├── dequant_q3_k.sycl          # Q3_K mixed-precision dequant
│   │   ├── dequant_q4_k.sycl          # Q4_K mixed-precision dequant
│   │   ├── dequant_q5_k.sycl          # Q5_K mixed-precision dequant
│   │   ├── dequant_q6_k.sycl          # Q6_K mixed-precision dequant
│   │   ├── dequant_iq2_xxs.sycl       # IQ2_XXS ultra-low-bit dequant
│   │   ├── dequant_iq2_xs.sycl        # IQ2_XS ultra-low-bit dequant
│   │   ├── dequant_iq3_xxs.sycl       # IQ3_XXS ultra-low-bit dequant
│   │   ├── dequant_iq4_nl.sycl        # IQ4_NL non-linear dequant
│   │   └── dequant_iq4_xs.sycl        # IQ4_XS extended small dequant
│   ├── matmul/
│   │   ├── quantized_matmul_fp16.sycl  # FP16 output matmul
│   │   ├── quantized_matmul_bf16.sycl  # BF16 output matmul
│   │   ├── quantized_matmul_int8.sycl  # INT8 output matmul
│   │   └── quantized_matmul_fp8.sycl   # FP8 output matmul
│   ├── xmx/
│   │   ├── xmx_matmul_core.sycl        # Core XMX matrix multiply
│   │   ├── xmx_block_scale_apply.sycl  # Block scaling application
│   │   ├── xmx_rope.sycl               # RoPE embedding via XMX
│   │   └── xmx_layer_norm.sycl         # Layer norm via XMX
│   └── utils/
│       ├── block_copy.sycl             # Optimized block memory copy
│       ├── tensor_slice.sycl           # Tensor slicing operations
│       └── warp_shuffle.sycl           # Warp-level communication
├── dispatchers/
│   ├── kernel_selector.sycl            # Runtime kernel selection
│   ├── xmx_feature_detector.sycl       # B60 vs B70 feature detection
│   └── kernel_cache.sycl               # Compiled kernel caching
├── memory/
│   ├── xpu_allocator.sycl              # XPU memory allocation
│   ├── pinned_host_buffer.sycl         # Pinned host memory for DMA
│   └── stream_manager.sycl             # SYCL stream management
└── CMakeLists.txt
```

## Kernel Design Principles

### 1. XMX-First Design

All compute kernels must target Intel XMX matrix engines. The SYCL kernel template:

```cpp
// Kernel template for XMX-optimized dequantization
template <int BLOCK_SIZE, int XMX_WIDTH>
__attribute__((sycl_kernel))
void dequant_kernel(
    const uint8_t* __restrict__ src,    // Quantized weight blocks
    const float* __restrict__ scales,    // Block scale factors
    float* __restrict__ dst,             // Dequantized output (FP16/BF16)
    sycl::nd_range<3> execution_range
) {
    // XMX matrix core utilization
    // Each work-item processes XMX_WIDTH elements per iteration
    // Block size must be multiple of XMX_WIDTH for coalesced access
}
```

### 2. B60 vs B70 Feature Detection

```cpp
// Runtime detection of XMX capabilities
struct XMXCapabilities {
    int xmx_int8_width;      // 256 (B60) or 512 (B70)
    int xmx_bf16_width;      // 256 (B60) or 512 (B70)
    int xmx_fp16_width;      // 256 (B60) or 512 (B70)
    bool supports_int4;       // True for both
    bool supports_mixed_precision_gemm; // True only for B70
    int max_work_group_size;
    int max_sub_group_size;
};

XMXCapabilities detect_xmx_capabilities(sycl::device dev);
```

### 3. Kernel Specialization Strategy

```
For each quantization format:
  1. Detect device capabilities (B60/B70)
  2. Select optimal block size (32, 64, 128, 256)
  3. Select XMX width (256-bit or 512-bit)
  4. Compile specialized kernel variant
  5. Cache compiled kernel for reuse
```

## Dequantization Kernel Details

### Q4_K_M Dequantization (Most Complex)

Q4_K_M uses a two-scale approach:
- **Primary scale:** Q4 quantized data (32 elements per block)
- **Secondary scale:** Q8 quantized data (256 elements per block)
- **Block scales:** Per-group scaling factors

```
Q4_K_M Block Layout (256 elements):
┌─────────────────────────────────────────────────────────┐
│  Q4 Data (32 blocks × 32 elements)  │  Q8 Data (8 blocks) │
│  32 × 4-bit values per sub-block    │  8 × 32 INT8 values │
├─────────────────────────────────────────────────────────┤
│  Min/Max Scale (2 × float16)     │  Group Scales (8)    │
└─────────────────────────────────────────────────────────┘

Dequantization Formula:
  output[i] = scale_q4 × q4_data[i] + scale_q8 × q8_data[i]
```

### Q5_K_M Dequantization

```
Q5_K_M Block Layout (256 elements):
┌─────────────────────────────────────────────────────────┐
│  Q5 Data (32 blocks × 32 elements)  │  Q8 Data (8 blocks) │
│  5-bit values packed in 64-bit words │  8 × 32 INT8 values │
├─────────────────────────────────────────────────────────┤
│  Min/Max Scale (2 × float16)     │  Group Scales (8)    │
└─────────────────────────────────────────────────────────┘
```

### Q6_K Dequantization (Three-Scale)

```
Q6_K Block Layout (256 elements):
┌─────────────────────────────────────────────────────────┐
│  Q4 Data (16 blocks × 32 elements)  │  Q8 Data (4 blocks) │
│  4-bit values                        │  8-bit values       │
├─────────────────────────────────────────────────────────┤
│  Q2 Data (8 blocks × 32 elements)   │  Group Scales (16)  │
│  2-bit values packed in 32-bit words │  Per-group scales   │
└─────────────────────────────────────────────────────────┘
```

## Quantized MatMul Kernel Details

### Direct INT4 MatMul via XMX

For B70 Battlemage, direct INT4 matrix multiplication bypasses dequantization:

```cpp
// B70 XMX INT4 matmul kernel
__attribute__((sycl_kernel))
void xmx_int4_matmul(
    const uint8_t* __restrict__ A,    // INT4 packed (32 elements per 128-bit word)
    const uint8_t* __restrict__ B,    // INT4 packed
    const float* __restrict__ scales_A,
    const float* __restrict__ scales_B,
    float* __restrict__ C,            // FP16 output
    int M, int N, int K,
    sycl::nd_range<3> execution_range
) {
    // XMX INT4: 64 elements per 512-bit operation (B70)
    // Accumulate in FP32, convert to FP16 at end
}
```

### Block-Scaled MatMul (All Formats)

Universal matmul kernel that handles all quantization formats:

```cpp
__attribute__((sycl_kernel))
void block_scaled_matmul(
    const void* __restrict__ A_quant,  // Quantized A weights
    const float* __restrict__ A_scales,
    const void* __restrict__ B_quant,  // Quantized B weights (activations)
    const float* __restrict__ B_scales,
    float* __restrict__ C,             // FP16 output
    int M, int N, int K,
    QuantFormat format,
    sycl::nd_range<3> execution_range
) {
    // 1. Dequantize A block (if needed)
    // 2. Dequantize B block (if needed)
    // 3. XMX matrix multiply
    // 4. Apply block scales
    // 5. Store result
}
```

## Memory Layout Optimization

### Row-Major Quantized Weights

```
Weight Tensor (M × K) stored as:
  [block_0][block_1]...[block_{M*K/BLOCK_SIZE - 1}]

Each block:
  [quantized_data][scale_factors]

Block alignment: 256-byte boundary for XMX coalescing
```

### Activation Buffer Layout

```
Activation Buffer (B × S × D):
  [batch_0][batch_1]...[batch_{B-1}]

Each batch:
  [sequence_0][sequence_1]...[sequence_{S-1}]

Each sequence:
  [feature_0][feature_1]...[feature_{D-1}]

Alignment: 128-byte boundary for optimal DMA
```

## Kernel Performance Tuning

### Work-Group Size Selection

| Format | Recommended WG Size | XMX Utilization | Notes |
|--------|-------------------|-----------------|-------|
| Q4_0 | 256 | 95% | Simple dequant, high throughput |
| Q4_K_M | 512 | 92% | Complex dequant, moderate overhead |
| Q5_K_M | 512 | 90% | 5-bit unpacking adds latency |
| Q6_K | 512 | 88% | Three-scale dequant, highest overhead |
| Q8_0 | 256 | 97% | Near-lossless, minimal dequant |
| FP8 | 512 | 99% | Native XMX, no dequant needed |

### Pipeline Optimization

```
For each forward pass:
  1. Prefetch next layer's quantized weights (async DMA)
  2. Dequantize current layer's weights (XMX)
  3. Execute matmul (XMX)
  4. Apply activation functions (SIMD)
  5. Overlap dequant of next layer with matmul of current
```

## Build Configuration

```cmake
# src/sycl/CMakeLists.txt
set(SYCL_COMPILER "dpcpp")
set(SYCL_FLAGS "-fsycl -fsycl-targets=spir64_gen -Xs -device=bmgx")

# B60 targets
set(B60_FLAGS "-Xs -device=atl")

# B70 targets
set(B70_FLAGS "-Xs -device=bmgx")

# Kernel compilation
sycl_compile(dequant_q4_k_m dequant_q4_k_m.sycl ${SYCL_FLAGS})
sycl_compile(xmx_matmul xmx_matmul_core.sycl ${SYCL_FLAGS})
```
