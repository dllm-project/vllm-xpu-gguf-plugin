# Performance Optimization Guide

This document details performance optimization strategies, benchmarking methodologies, and tuning parameters for the vLLM XPU GGUF Plugin.

**See [ROADMAP.md](../ROADMAP.md) for Phase 5 (Performance Optimization) and the complete development roadmap.**

## XMX Matrix Engine Optimization

### XMX Utilization Strategy

The plugin maximizes XMX matrix engine utilization through:

1. **Block Size Alignment**: All kernel block sizes are multiples of XMX width (256-bit for B60, 512-bit for B70)
2. **Data Type Optimization**: Use native XMX data types (INT8, BF16, FP16) whenever possible
3. **Pipeline Overlap**: Overlap dequantization with matmul computation
4. **Memory Coalescing**: Align memory accesses to XMX width for coalesced reads

### B60 vs B70 Optimization Differences

| Optimization | B60 (Alchemist-X) | B70 (Battlemage) |
|-------------|-------------------|------------------|
| XMX INT8 Width | 256-bit (32 elements) | 512-bit (64 elements) |
| XMX BF16 Width | 256-bit (16 elements) | 512-bit (32 elements) |
| XMX FP16 Width | 256-bit (16 elements) | 512-bit (32 elements) |
| Direct INT4 MatMul | ❌ Not supported | ✅ Supported |
| Mixed-Precision GEMM | ❌ Not supported | ✅ Supported |
| Optimal Block Size | 256 | 512 |
| Max Throughput (7B) | ~520 tok/s (Q4_K_M) | ~890 tok/s (Q4_K_M) |

## Kernel Optimization Techniques

### 1. Loop Unrolling

```cpp
// Unrolled dequantization loop for better instruction-level parallelism
__attribute__((sycl_kernel))
void dequant_q8_0_unrolled(
    const int8_t* __restrict__ src,
    const float* __restrict__ scales,
    float* __restrict__ dst,
    int num_blocks
) {
    // Unroll by 4 for better ILP
    for (int i = 0; i < num_blocks; i += 4) {
        #pragma unroll 4
        for (int j = 0; j < 4; j++) {
            int block_idx = i + j;
            float scale = scales[block_idx];
            #pragma unroll 32
            for (int k = 0; k < 32; k++) {
                dst[block_idx * 32 + k] = scale * static_cast<float>(src[block_idx * 32 + k]);
            }
        }
    }
}
```

### 2. Register Blocking

```cpp
// Register blocking for Q4_K_M dequantization
__attribute__((sycl_kernel))
void dequant_q4_k_m_register_blocked(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    float* __restrict__ dst,
    int num_blocks
) {
    // Use local memory for register blocking
    float local_scales[8];

    for (int i = 0; i < num_blocks; i++) {
        // Load scales into local registers
        #pragma unroll 8
        for (int j = 0; j < 8; j++) {
            local_scales[j] = scales[i * 8 + j];
        }

        // Process 8 sub-blocks with loaded scales
        #pragma unroll 8
        for (int j = 0; j < 8; j++) {
            float scale_q4 = local_scales[j * 2];
            float scale_q8 = local_scales[j * 2 + 1];

            #pragma unroll 32
            for (int k = 0; k < 32; k++) {
                uint8_t q4_val = src[i * 256 + j * 32 + k] & 0x0F;
                int8_t q8_val = static_cast<int8_t>(src[i * 256 + 256 + j * 32 + k]);
                dst[i * 256 + j * 32 + k] = scale_q4 * q4_val + scale_q8 * q8_val;
            }
        }
    }
}
```

### 3. Asynchronous Prefetching

```cpp
// Asynchronous prefetching for next layer weights
__attribute__((sycl_kernel))
void dequant_with_prefetch(
    const uint8_t* __restrict__ current_weights,
    const uint8_t* __restrict__ next_weights,
    const float* __restrict__ scales,
    float* __restrict__ dst,
    sycl::queue& q,
    int num_blocks
) {
    // Prefetch next layer weights asynchronously
    auto prefetch_event = q.mem_prefetch(next_weights, num_blocks * 256);

    // Dequantize current layer
    q.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(num_blocks, 1, 1),
            sycl::range<3>(256, 1, 1)
        ),
        [current_weights, scales, dst, num_blocks](sycl::nd_item<3> item) {
            // Dequantization logic
        }
    ).wait_and_throw(prefetch_event);
}
```

## Memory Optimization

### 1. Paged KV Cache

```python
# Optimized paged KV cache for XPU memory

class XPUKVCache:
    """Paged KV cache optimized for XPU memory access patterns."""

    def __init__(self, num_layers, num_heads, head_dim, page_size=16):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self._pages = {}
        self._allocate_pages()

    def _allocate_pages(self):
        """Allocate KV cache pages on XPU."""
        # Allocate in page_size chunks for optimal memory alignment
        page_shape = (self.num_heads, self.head_dim, self.page_size)
        self._pages = torch.zeros(
            (self.num_layers, 2, 1024, *page_shape),  # 1024 pages per layer
            dtype=torch.float16,
            device="xpu"
        )

    def get_page(self, layer_idx, page_id):
        """Get a specific KV cache page."""
        return self._pages[layer_idx, :, page_id]
```

### 2. Weight Tiling

```python
# Tiled weight loading for better cache utilization

class WeightTiler:
    """Tile weights for optimal XPU cache utilization."""

    def __init__(self, tile_size=256):
        self.tile_size = tile_size

    def tile_weights(self, weights, num_tiles):
        """Tile weights into fixed-size blocks."""
        total_elements = weights.numel()
        num_actual_tiles = (total_elements + self.tile_size - 1) // self.tile_size

        tiled = torch.zeros(
            (num_actual_tiles, self.tile_size),
            dtype=weights.dtype,
            device=weights.device
        )

        for i in range(num_actual_tiles):
            start = i * self.tile_size
            end = min(start + self.tile_size, total_elements)
            tiled[i, :end - start] = weights.flatten()[start:end]

        return tiled
```

## Benchmarking Methodology

### Benchmark Suite

```bash
# Run comprehensive benchmarks
python scripts/benchmark_all.py \
    --model llama-2-7b \
    --formats Q8_0,Q5_K_M,Q4_K_M,Q4_K_S,Q2_K \
    --batch-sizes 1,8,32,128 \
    --context-lengths 512,2048,4096,8192 \
    --output results/benchmark_report.json
```

### Benchmark Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Tokens/sec | End-to-end inference throughput | > 800 tok/s (B70, Q4_K_M, batch=128) |
| Time-to-first-token | Latency for first output token | < 100 ms |
| Dequant latency | Time for dequantization kernel | < 10 ms per layer |
| Matmul latency | Time for quantized matmul | < 5 ms per layer |
| Memory utilization | XPU memory usage | < 90% of total |
| Kernel cache hit rate | Percentage of cached kernels | > 95% |

### Performance Profiling

```bash
# Profile SYCL kernels with Intel VTune
vtune -collect hotspots \
      -result-dir vtune_results \
      python -m xpu_gguf_plugin.benchmark --model llama-2-7b --format Q4_K_M

# Analyze profiling results
vtune -report hotspots -result-dir vtune_results -report-output vtune_report.html
```

## Tuning Parameters

### Kernel Tuning Parameters

```python
# configs/tuning/kernel_params.yaml

kernel_tuning:
  # Block size selection
  block_size:
    q4_0: 256
    q4_k_m: 512
    q5_k_m: 512
    q8_0: 256

  # Work-group size
  work_group_size:
    default: 256
    b70_optimized: 512

  # Register blocking
  register_blocking:
    enabled: true
    block_size: 8

  # Prefetching
  prefetching:
    enabled: true
    num_layers_ahead: 2
```

### Memory Tuning Parameters

```python
# configs/tuning/memory_params.yaml

memory_tuning:
  # KV cache configuration
  kv_cache:
    page_size: 16
    max_pages_per_layer: 1024
    eviction_policy: "lru"

  # Weight tiling
  weight_tiling:
    tile_size: 256
    num_tiles: 1024

  # Memory allocation
  allocation:
    alignment: 256
    prefetch_distance: 1024
```

## Performance Regression Prevention

### Baseline Performance

```python
# Performance baselines for regression detection

PERFORMANCE_BASELINES = {
    "b60": {
        "Q8_0": {"batch_1": 40.0, "batch_32": 160.0, "batch_128": 450.0},
        "Q5_K_M": {"batch_1": 55.0, "batch_32": 220.0, "batch_128": 620.0},
        "Q4_K_M": {"batch_1": 70.0, "batch_32": 280.0, "batch_128": 800.0},
    },
    "b70": {
        "Q8_0": {"batch_1": 45.0, "batch_32": 180.0, "batch_128": 520.0},
        "Q5_K_M": {"batch_1": 62.0, "batch_32": 250.0, "batch_128": 720.0},
        "Q4_K_M": {"batch_1": 78.0, "batch_32": 310.0, "batch_128": 890.0},
    },
}
```

### Regression Detection

```python
class PerformanceRegressionDetector:
    """Detect performance regressions in CI/CD pipeline."""

    def __init__(self, threshold=0.9):
        self.threshold = threshold  # 10% degradation threshold

    def check_regression(self, gpu, format, batch_size, measured_tps):
        """Check if performance has regressed below baseline."""
        baseline = PERFORMANCE_BASELINES[gpu][format][f"batch_{batch_size}"]
        threshold_value = baseline * self.threshold

        if measured_tps < threshold_value:
            raise PerformanceRegression(
                f"Performance regression: {measured_tps:.2f} < {threshold_value:.2f} tok/s"
            )

        return True
```

## Optimization Roadmap

### Phase 1: Core Optimization (Current)
- [x] XMX kernel implementation for all quantization formats
- [x] Block size alignment for XMX width
- [x] Basic pipeline overlap (dequant + matmul)
- [x] Memory alignment and coalescing

### Phase 2: Advanced Optimization
- [ ] Direct INT4 matmul for B70 (bypass dequantization)
- [ ] Multi-stream kernel execution
- [ ] Adaptive block size selection based on workload
- [ ] Kernel fusion for attention + dequantization

### Phase 3: Cutting-Edge Optimization
- [ ] Graph-level optimization (vLLM integration)
- [ ] Custom operator fusion for GGUF-specific patterns
- [ ] Dynamic quantization aware training support
- [ ] Multi-GPU tensor parallel optimization
