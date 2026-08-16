# Testing Strategy & CI Pipeline

This document defines the comprehensive testing strategy for the vLLM XPU GGUF Plugin, ensuring numerical accuracy, performance, and compatibility across all supported formats and models.

**See [ROADMAP.md](../ROADMAP.md) for Phase 4 (Comprehensive Testing) and how it fits into the complete development timeline.**

## Test Categories

### 1. Unit Tests

Test individual components in isolation:

```
tests/
├── unit/
│   ├── test_gguf_parser.py          # GGUF binary parser tests
│   ├── test_tensor_mapper.py        # Tensor name mapping tests
│   ├── test_quantization_registry.py # Quantization format registry tests
│   ├── test_rope_handler.py         # RoPE scaling tests
│   ├── test_kv_cache_manager.py     # KV cache management tests
│   └── test_dtype_mapping.py        # Data type mapping tests
├── integration/
│   ├── test_plugin_registration.py  # Plugin registration tests
│   ├── test_weight_loading.py       # End-to-end weight loading tests
│   ├── test_forward_pass.py         # Forward pass integration tests
│   └── test_model_inference.py      # Full model inference tests
├── kernel/
│   ├── test_dequant_kernels.py      # SYCL dequantization kernel tests
│   ├── test_matmul_kernels.py       # SYCL matmul kernel tests
│   ├── test_rope_kernels.py         # SYCL RoPE kernel tests
│   └── test_xmx_features.py         # XMX feature detection tests
├── performance/
│   ├── benchmark_dequant.py         # Dequantization performance benchmarks
│   ├── benchmark_matmul.py          # Matmul performance benchmarks
│   ├── benchmark_inference.py       # End-to-end inference benchmarks
│   └── benchmark_comparison.py      # Cross-device performance comparison
└── smoke/
    └── smoke_test.py                # Quick smoke test for CI
```

### 2. Numerical Accuracy Tests

Verify that quantized inference matches FP16 reference within tolerance:

```python
# tests/integration/test_numerical_accuracy.py

import torch
import numpy as np

class NumericalAccuracyTest:
    """Verify quantized outputs match FP16 reference within tolerance."""

    def __init__(self, tolerance=0.01):
        self.tolerance = tolerance  # 1% tolerance for quantized outputs

    def test_dequant_accuracy(self, format_name: str, tensor_shape: tuple):
        """Test dequantization accuracy for a specific format."""
        # Generate random FP16 tensor
        fp16_tensor = torch.randn(tensor_shape, dtype=torch.float16, device="xpu")

        # Quantize to target format
        quant_tensor = self._quantize(fp16_tensor, format_name)

        # Dequantize back to FP16
        dequant_tensor = self._dequantize(quant_tensor, format_name)

        # Verify accuracy
        max_error = torch.max(torch.abs(fp16_tensor - dequant_tensor)).item()
        assert max_error < self.tolerance, \
            f"Dequantization error {max_error} exceeds tolerance {self.tolerance}"

    def test_matmul_accuracy(self, format_name: str, M: int, N: int, K: int):
        """Test quantized matmul accuracy."""
        # Generate random matrices
        A_fp16 = torch.randn(M, K, dtype=torch.float16, device="xpu")
        B_fp16 = torch.randn(K, N, dtype=torch.float16, device="xpu")

        # Compute FP16 reference
        C_fp16 = torch.matmul(A_fp16, B_fp16)

        # Quantize and compute quantized matmul
        A_quant = self._quantize(A_fp16, format_name)
        B_quant = self._quantize(B_fp16, format_name)
        C_quant = self._quantized_matmul(A_quant, B_quant, format_name)

        # Verify accuracy
        max_error = torch.max(torch.abs(C_fp16 - C_quant)).item()
        assert max_error < self.tolerance, \
            f"Matmul error {max_error} exceeds tolerance {self.tolerance}"
```

### 3. Performance Benchmarks

Measure inference throughput across formats and batch sizes:

```python
# tests/performance/benchmark_inference.py

import time
import torch

class InferenceBenchmark:
    """Benchmark inference throughput for different configurations."""

    def __init__(self, model_path: str, device: str = "xpu"):
        self.model_path = model_path
        self.device = device

    def benchmark_format(self, format_name: str, batch_size: int, context_length: int):
        """Benchmark inference for a specific format and configuration."""
        # Load model with specified format
        model = self._load_model(format_name)

        # Warmup
        self._warmup(model, batch_size, context_length)

        # Benchmark
        start_time = time.perf_counter()
        for _ in range(100):
            output = self._forward_pass(model, batch_size, context_length)
        end_time = time.perf_counter()

        # Calculate metrics
        elapsed = end_time - start_time
        tokens_per_second = (batch_size * context_length * 100) / elapsed

        return {
            "format": format_name,
            "batch_size": batch_size,
            "context_length": context_length,
            "tokens_per_second": tokens_per_second,
            "latency_ms": (elapsed / 100) * 1000,
        }

    def benchmark_all_formats(self, batch_size: int, context_length: int):
        """Benchmark all supported formats."""
        formats = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q2_K"]
        results = []

        for format_name in formats:
            result = self.benchmark_format(format_name, batch_size, context_length)
            results.append(result)
            print(f"{format_name}: {result['tokens_per_second']:.2f} tok/s")

        return results
```

### 4. Compatibility Tests

Test against real models from Hugging Face:

```python
# tests/integration/test_model_compatibility.py

import pytest

class ModelCompatibilityTest:
    """Test plugin compatibility with real models."""

    @pytest.mark.parametrize("model_id", [
        "meta-llama/Llama-2-7b-hf",
        "mistralai/Mistral-7B-v0.1",
        "google/gemma-7b",
        "Qwen/Qwen2-7B",
        "microsoft/phi-2",
    ])
    @pytest.mark.parametrize("format", ["Q4_K_M", "Q5_K_M", "Q8_0"])
    def test_model_inference(self, model_id: str, format: str):
        """Test inference for a specific model and format."""
        # Load model
        model = self._load_model(model_id, format)

        # Run inference
        input_ids = torch.randint(0, 1000, (1, 100), device="xpu")
        output = model(input_ids)

        # Verify output shape
        assert output.shape[0] == 1
        assert output.shape[1] == 100

        # Verify output is not NaN
        assert not torch.isnan(output).any()

    @pytest.mark.parametrize("model_id", [
        "mistralai/Mixtral-8x7B-v0.1",
        "deepseek-ai/DeepSeek-Coder-V2-Lite",
    ])
    def test_moe_model_inference(self, model_id: str):
        """Test inference for MoE models."""
        model = self._load_model(model_id, "Q4_K_M")
        input_ids = torch.randint(0, 1000, (1, 100), device="xpu")
        output = model(input_ids)
        assert output.shape[0] == 1
```

## CI Pipeline Configuration

### GitHub Actions Workflow

```yaml
# .github/workflows/ci.yml

name: CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.10', '3.11']
        gpu: [b60, b70]

    steps:
    - uses: actions/checkout@v4

    - name: Set up Python
      uses: actions/setup-python@v5
      with:
        python-version: ${{ matrix.python-version }}

    - name: Install Intel oneAPI
      run: |
        wget https://registrationcenter-download.intel.com/akdlm/IRC_NAS/...
        sudo ./l_oneapi-basekit-2024.1.0.565_offline.sh

    - name: Install dependencies
      run: |
        source /opt/intel/oneapi/setvars.sh
        pip install -e .[dev]

    - name: Run unit tests
      run: pytest tests/unit/ -v

    - name: Run integration tests
      run: pytest tests/integration/ -v

    - name: Run kernel tests
      run: pytest tests/kernel/ -v

    - name: Run performance benchmarks
      run: pytest tests/performance/ -v --benchmark-only

    - name: Upload benchmark results
      uses: actions/upload-artifact@v4
      with:
        name: benchmarks-${{ matrix.gpu }}-${{ matrix.python-version }}
        path: tests/performance/results/
```

### Test Execution Commands

```bash
# Run all tests
pytest tests/ -v

# Run specific test categories
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/kernel/ -v
pytest tests/performance/ -v

# Run with coverage
pytest tests/ --cov=xpu_gguf_plugin --cov-report=html

# Run benchmarks
pytest tests/performance/ --benchmark-only --benchmark-save=results

# Run smoke test (quick check)
python tests/smoke_test.py
```

## Test Data & Fixtures

### Test Model Files

```python
# tests/fixtures/test_models.py

import pytest

@pytest.fixture
def sample_gguf_file():
    """Provide a sample GGUF file for testing."""
    return "tests/fixtures/models/llama-2-7b-q4_k_m.gguf"

@pytest.fixture
def sample_tensor_data():
    """Provide sample tensor data for kernel testing."""
    return {
        "q4_0": {
            "data": np.random.randint(0, 16, size=(1024,)).astype(np.uint8),
            "scales": np.random.rand(32).astype(np.float32),
            "shape": (1024,),
        },
        "q8_0": {
            "data": np.random.randint(-128, 127, size=(1024,)).astype(np.int8),
            "scales": np.random.rand(32).astype(np.float32),
            "shape": (1024,),
        },
    }
```

## Performance Regression Detection

### Benchmark Baselines

```python
# tests/performance/baselines.py

class PerformanceBaseline:
    """Performance baselines for regression detection."""

    BASELINES = {
        "Q8_0": {
            "batch_size_1": 45.0,      # tokens/sec
            "batch_size_32": 180.0,
            "batch_size_128": 520.0,
        },
        "Q5_K_M": {
            "batch_size_1": 62.0,
            "batch_size_32": 250.0,
            "batch_size_128": 720.0,
        },
        "Q4_K_M": {
            "batch_size_1": 78.0,
            "batch_size_32": 310.0,
            "batch_size_128": 890.0,
        },
    }

    def check_regression(self, format_name: str, batch_size: int, measured_tps: float):
        """Check if performance has regressed below baseline."""
        baseline = self.BASELINES[format_name][f"batch_size_{batch_size}"]
        threshold = baseline * 0.9  # 10% tolerance

        if measured_tps < threshold:
            raise PerformanceRegression(
                f"Performance regression detected for {format_name} "
                f"batch_size={batch_size}: {measured_tps:.2f} < {threshold:.2f} tok/s"
            )
```

## Test Reporting

### Test Results Format

```json
{
  "test_run": {
    "timestamp": "2026-08-09T12:00:00Z",
    "commit": "abc123",
    "gpu": "b70",
    "python_version": "3.11",
    "results": {
      "unit_tests": {
        "passed": 150,
        "failed": 0,
        "skipped": 5
      },
      "integration_tests": {
        "passed": 50,
        "failed": 0,
        "skipped": 2
      },
      "kernel_tests": {
        "passed": 80,
        "failed": 0,
        "skipped": 0
      },
      "performance": {
        "Q8_0": {
          "batch_size_1": 46.2,
          "batch_size_32": 185.0,
          "batch_size_128": 530.0
        },
        "Q4_K_M": {
          "batch_size_1": 80.1,
          "batch_size_32": 315.0,
          "batch_size_128": 900.0
        }
      }
    }
  }
}
```
