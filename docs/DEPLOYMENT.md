# Deployment & Production Guide

This document covers production deployment strategies, monitoring, and operational considerations for the vLLM XPU GGUF Plugin.

**See [ROADMAP.md](../ROADMAP.md) for Phase 6 (Production Deployment) and the complete production timeline.**

## Deployment Architectures

### Single-Node Deployment

```
┌─────────────────────────────────────────────────────────────┐
│                    Single Node (B70)                         │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  vLLM Server (v0.5+)                                 │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │  vllm-xpu-gguf-plugin                          │  │  │
│  │  │  - Weight Loader                               │  │  │
│  │  │  - SYCL Kernels                                │  │  │
│  │  │  - XPU Memory Manager                          │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │  Intel Arc Pro B70 (256 XMX cores)              │  │  │
│  │  │  - 192 GB HBM                                   │  │  │
│  │  │  - 512-bit XMX INT8                             │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Multi-Node Tensor Parallel Deployment

```
┌─────────────────────────────────────────────────────────────┐
│                    Node 1 (B70)                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  vLLM Worker (TP Rank 0)                             │  │
│  │  - Partial model shards                              │  │
│  │  - Local XPU memory                                  │  │
│  └───────────────────────────────────────────────────────┘  │
│                          │                                   │
│                     NCCL / UCX                               │
│                          │                                   │
├─────────────────────────────────────────────────────────────┤
│                    Node 2 (B70)                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  vLLM Worker (TP Rank 1)                             │  │
│  │  - Partial model shards                              │  │
│  │  - Local XPU memory                                  │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Production Configuration

### vLLM Server Configuration

```yaml
# configs/production/vllm_config.yaml

server:
  host: "0.0.0.0"
  port: 8000
  api_key: "${VLLM_API_KEY}"

model:
  model: "${MODEL_PATH}"
  quantization: "GGUF"
  tensor_parallel_size: 1
  pipeline_parallel_size: 1

gpu:
  device: "xpu"
  memory_fraction: 0.9
  max_model_len: 32768

plugin:
  name: "xpu_gguf"
  enabled: true
  xmx_optimization: true
  kernel_cache_size: 100

serving:
  max_batch_size: 128
  max_num_seqs: 256
  max_concurrent_requests: 100
  request_timeout: 300

logging:
  level: "INFO"
  format: "json"
  output: "/var/log/vllm-xpu-gguf.log"
```

### Environment Variables

```bash
# Required environment variables
export VLLM_API_KEY="your-api-key-here"
export MODEL_PATH="/path/to/model.gguf"
export ONEAPI_ROOT="/opt/intel/oneapi"

# Optional tuning
export VLLM_XPU_GGUF_MAX_BATCH_SIZE=128
export VLLM_XPU_GGUF_KERNEL_CACHE_SIZE=100
export VLLM_XPU_GGUF_XMX_OPTIMIZATION=1
```

## Monitoring & Observability

### Metrics Collection

```python
# src/python/monitoring.py

import prometheus_client

# Plugin metrics
PLUGIN_METRICS = {
    "dequant_latency_seconds": prometheus_client.Histogram(
        "xpu_gguf_dequant_latency_seconds",
        "Dequantization kernel latency",
        buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    ),
    "matmul_latency_seconds": prometheus_client.Histogram(
        "xpu_gguf_matmul_latency_seconds",
        "Matmul kernel latency",
        buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    ),
    "inference_tokens_per_second": prometheus_client.Gauge(
        "xpu_gguf_inference_tokens_per_second",
        "Inference throughput"
    ),
    "xpu_memory_used_bytes": prometheus_client.Gauge(
        "xpu_gguf_xpu_memory_used_bytes",
        "XPU memory usage"
    ),
    "xpu_memory_total_bytes": prometheus_client.Gauge(
        "xpu_gguf_xpu_memory_total_bytes",
        "Total XPU memory"
    ),
    "kernel_cache_hits": prometheus_client.Counter(
        "xpu_gguf_kernel_cache_hits_total",
        "Kernel cache hits"
    ),
    "kernel_cache_misses": prometheus_client.Counter(
        "xpu_gguf_kernel_cache_misses_total",
        "Kernel cache misses"
    ),
}
```

### Health Checks

```python
# src/python/health.py

class HealthChecker:
    """Monitor plugin health and XPU status."""

    def check_xpu_status(self) -> dict:
        """Check XPU device status."""
        try:
            memory_info = torch.xpu.mem_get_info()
            total = memory_info[1]
            allocated = memory_info[0]
            free = total - allocated

            return {
                "status": "healthy",
                "xpu_available": True,
                "memory_total": total,
                "memory_allocated": allocated,
                "memory_free": free,
                "memory_utilization": allocated / total,
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "xpu_available": False,
            }

    def check_kernel_cache(self) -> dict:
        """Check kernel cache status."""
        cache = KernelCache.instance()
        return {
            "status": "healthy",
            "cache_size": cache.size(),
            "cache_capacity": cache.capacity(),
            "cache_utilization": cache.size() / cache.capacity(),
        }
```

## Scaling Strategies

### Horizontal Scaling

```bash
# Deploy multiple vLLM instances behind a load balancer
docker run -d \
  --name vllm-worker-1 \
  --gpus all \
  -e VLLM_API_KEY=$VLLM_API_KEY \
  -e MODEL_PATH=$MODEL_PATH \
  vllm-xpu-gguf:latest

docker run -d \
  --name vllm-worker-2 \
  --gpus all \
  -e VLLM_API_KEY=$VLLM_API_KEY \
  -e MODEL_PATH=$MODEL_PATH \
  vllm-xpu-gguf:latest
```

### Vertical Scaling

```python
# Dynamically adjust batch size based on XPU memory

class AdaptiveBatchSizer:
    """Adjust batch size based on available XPU memory."""

    def __init__(self, min_batch=1, max_batch=256):
        self.min_batch = min_batch
        self.max_batch = max_batch

    def get_optimal_batch_size(self) -> int:
        """Calculate optimal batch size based on available memory."""
        total, allocated = torch.xpu.mem_get_info()
        free = total - allocated

        # Estimate memory per request
        memory_per_request = self._estimate_memory_per_request()

        # Calculate max batch size
        max_batch = int(free / memory_per_request)

        return max(self.min_batch, min(self.max_batch, max_batch))
```

## Rollout Strategy

### Canary Deployment

```bash
# Deploy to 10% of traffic
kubectl set image deployment/vllm-server \
  vllm-server=vllm-xpu-gguf:canary

# Monitor metrics
kubectl logs -f deployment/vllm-server | grep "error\|warning"

# If metrics are good, rollout to 100%
kubectl rollout status deployment/vllm-server

# If issues detected, rollback
kubectl rollout undo deployment/vllm-server
```

### Blue-Green Deployment

```bash
# Deploy new version to green environment
kubectl apply -f deployment-green.yaml

# Switch traffic to green
kubectl patch service vllm-service -p '{"spec":{"selector":{"version":"green"}}}'

# Monitor for issues
kubectl logs -f deployment/vllm-server-green

# If issues, switch back to blue
kubectl patch service vllm-service -p '{"spec":{"selector":{"version":"blue"}}}'
```

## Disaster Recovery

### Fallback to CPU

```python
# Automatic fallback to CPU if XPU fails

class FallbackManager:
    """Manage fallback from XPU to CPU if XPU becomes unavailable."""

    def __init__(self):
        self.fallback_enabled = True
        self.fallback_threshold = 3  # Number of consecutive failures

    def execute_with_fallback(self, operation: Callable):
        """Execute operation with automatic fallback."""
        failures = 0
        while failures < self.fallback_threshold:
            try:
                return operation()
            except RuntimeError as e:
                if "XPU" in str(e):
                    failures += 1
                    if failures >= self.fallback_threshold:
                        logger.warning("XPU unavailable, falling back to CPU")
                        return self._fallback_to_cpu(operation)
                else:
                    raise
```

### Model Backup & Recovery

```bash
# Backup model files
rsync -av /models/ /backup/models/

# Restore from backup
rsync -av /backup/models/ /models/

# Verify model integrity
python scripts/verify_model.py /models/model.gguf
```
