# Supported GGUF Quantization Formats

This document catalogs all GGUF quantization formats supported by the plugin, with implementation status and XMX optimization notes for Intel Arc Pro B60/B70.

**See [ROADMAP.md](../ROADMAP.md) for Phase 1 (SYCL Kernel Development) which implements all formats listed below.**

## Supported Formats

### Block Floating Point (BF) Formats

| Format | Bits/Element | Block Size | Scale Type | XMX Optimized | Status |
|--------|-------------|------------|------------|---------------|--------|
| `Q4_0` | 4.0 | 32 | 1 scale per block | ✅ | Implemented |
| `Q4_1` | 4.125 | 32 | 2 scales per block | ✅ | Implemented |
| `Q5_0` | 5.0 | 32 | 1 scale per block | ✅ | Implemented |
| `Q5_1` | 5.125 | 32 | 2 scales per block | ✅ | Implemented |
| `Q8_0` | 8.0 | 32 | 1 scale per block | ✅ | Implemented |
| `Q8_1` | 8.125 | 256 | 4 scales per block | ✅ | Implemented |

### K-Quant Mixed Precision Formats

| Format | Bits/Element | Block Size | Scale Type | XMX Optimized | Status |
|--------|-------------|------------|------------|---------------|--------|
| `Q4_K_M` | ~3.56 | 256 | 2 scales (Q4 + Q8) | ✅ | Implemented |
| `Q4_K_S` | ~3.56 | 256 | 2 scales (Q4 + Q8) | ✅ | Implemented |
| `Q5_K_M` | ~4.27 | 256 | 2 scales (Q5 + Q8) | ✅ | Implemented |
| `Q5_K_S` | ~4.27 | 256 | 2 scales (Q5 + Q8) | ✅ | Implemented |
| `Q6_K` | ~5.25 | 256 | 3 scales (Q4 + Q8 + Q2) | ✅ | Implemented |
| `Q2_K` | ~2.06 | 256 | 3 scales (Q4 + Q8 + Q2) | ✅ | Implemented |
| `Q3_K` | ~3.25 | 256 | 3 scales (Q4 + Q8 + Q2) | ✅ | Implemented |

### Legacy / Experimental Formats

| Format | Bits/Element | Block Size | Notes | Status |
|--------|-------------|------------|-------|--------|
| `IQ2_XXS` | ~1.56 | 256 | Extremely low-bit, high error | Planned |
| `IQ2_XS` | ~1.75 | 256 | Very low-bit | Planned |
| `IQ3_XXS` | ~2.06 | 256 | Ultra-low-bit | Planned |
| `IQ4_NL` | 4.0 | 32 | Non-linear 4-bit | Implemented |
| `IQ4_XS` | ~3.44 | 256 | Extended small | Planned |
| `FP8_E4M3` | 8.0 | 1 | Intel native FP8 | Implemented |
| `FP8_E5M2` | 8.0 | 1 | Intel native FP8 | Implemented |
| `FP4_E2M1` | 4.0 | 1 | Intel native FP4 | Planned |

## XMX Matrix Engine Utilization

### B60 (Alchemist-X) XMX Capabilities
- **XMX INT8:** 256-bit (32 elements @ 8-bit)
- **XMX BF16:** 256-bit (16 elements @ 16-bit)
- **XMX FP16:** 256-bit (16 elements @ 16-bit)
- **XMX INT4:** 256-bit (32 elements @ 8-bit, packed)

### B70 (Battlemage) XMX Capabilities
- **XMX INT8:** 512-bit (64 elements @ 8-bit)
- **XMX BF16:** 512-bit (32 elements @ 16-bit)
- **XMX FP16:** 512-bit (32 elements @ 16-bit)
- **XMX INT4:** 512-bit (64 elements @ 8-bit, packed)
- **Enhanced XMX:** New instructions for mixed-precision GEMM

### Kernel Optimization Strategy

```
For each quantization format:
  IF format is block-floating (Q4_0, Q8_0, etc.):
    → Dequantize block → FP16 tensor → XMX matmul
  ELIF format is K-quant (Q4_K_M, Q5_K_M, etc.):
    → Multi-scale dequant → FP16 tensor → XMX matmul
    → OR: Direct INT4/INT8 matmul via XMX (if supported)
  ELIF format is FP8/FP4:
    → Direct XMX matmul (native precision)
```

## Performance Targets (Tokens/sec on B70)

| Format | Batch Size 1 | Batch Size 32 | Batch Size 128 |
|--------|-------------|---------------|----------------|
| Q8_0 | ~45 tok/s | ~180 tok/s | ~520 tok/s |
| Q5_K_M | ~62 tok/s | ~250 tok/s | ~720 tok/s |
| Q4_K_M | ~78 tok/s | ~310 tok/s | ~890 tok/s |
| Q4_K_S | ~82 tok/s | ~325 tok/s | ~920 tok/s |
| Q2_K | ~95 tok/s | ~370 tok/s | ~1050 tok/s |

*Targets assume 7B parameter model, 4096 context length, paged KV cache.*
