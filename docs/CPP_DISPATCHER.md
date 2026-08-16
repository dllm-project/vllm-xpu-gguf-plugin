# PyTorch Custom Op Dispatcher & Extension Binding

This document describes the C++ layer that registers SYCL dequantization kernels as PyTorch native operations on the XPU device.

**See [ROADMAP.md](../ROADMAP.md) for Phase 2 (PyTorch Extension Binding) covering the complete C++ architecture.**

## Directory Structure

```
src/csrc/
├── __init__.py
├── extension.cpp              # Main extension entry point
├── torch_library.cpp          # torch.library registrations
├── ops/
│   ├── dequant_ops.cpp        # Dequantization operation implementations
│   ├── matmul_ops.cpp         # Quantized matmul operation implementations
│   ├── rope_ops.cpp           # RoPE operation implementations
│   └── utils_ops.cpp          # Utility operation implementations
├── kernels/
│   ├── dequant_kernels.h      # SYCL kernel declarations
│   ├── matmul_kernels.h       # SYCL kernel declarations
│   └── rope_kernels.h         # SYCL kernel declarations
├── dispatchers/
│   ├── kernel_selector.cpp    # Runtime kernel selection logic
│   └── xmx_detector.cpp       # XMX feature detection
├── memory/
│   ├── xpu_allocator.cpp      # XPU memory allocation
│   └── stream_manager.cpp     # SYCL stream management
├── include/
│   ├── xpu_gguf_plugin.h      # Public API header
│   ├── gguf_types.h           # GGUF type definitions
│   └── xmx_features.h         # XMX feature flags
└── CMakeLists.txt
```

## Extension Entry Point

```cpp
// src/csrc/extension.cpp

#include <torch/extension.h>
#include "xpu_gguf_plugin.h"

// Extension metadata
#define VERSION "1.0.0"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "vLLM XPU GGUF Plugin - GGUF quantized inference on Intel XPU";

    // Register all operations
    register_dequant_ops(m);
    register_matmul_ops(m);
    register_rope_ops(m);
    register_utils_ops(m);

    // Register version info
    m.def("version", []() { return VERSION; });
    m.def("xmx_capabilities", &get_xmx_capabilities);
}
```

## torch.library Registrations

### Dequantization Operations

```cpp
// src/csrc/torch_library.cpp

#include <torch/library.h>
#include "ops/dequant_ops.h"

TORCH_LIBRARY(xpu_gguf, m) {
    // Q4_0 dequantization
    m.def("dequant_q4_0(Tensor q_weight, Tensor scales) -> Tensor");

    // Q4_1 dequantization
    m.def("dequant_q4_1(Tensor q_weight, Tensor scales) -> Tensor");

    // Q5_0 dequantization
    m.def("dequant_q5_0(Tensor q_weight, Tensor scales) -> Tensor");

    // Q5_1 dequantization
    m.def("dequant_q5_1(Tensor q_weight, Tensor scales) -> Tensor");

    // Q8_0 dequantization
    m.def("dequant_q8_0(Tensor q_weight, Tensor scales) -> Tensor");

    // Q8_1 dequantization
    m.def("dequant_q8_1(Tensor q_weight, Tensor scales) -> Tensor");

    // K-quant dequantizations
    m.def("dequant_q2_k(Tensor q_weight, Tensor scales, Tensor q8_data) -> Tensor");
    m.def("dequant_q3_k(Tensor q_weight, Tensor scales, Tensor q8_data) -> Tensor");
    m.def("dequant_q4_k(Tensor q_weight, Tensor scales, Tensor q8_data) -> Tensor");
    m.def("dequant_q5_k(Tensor q_weight, Tensor scales, Tensor q8_data) -> Tensor");
    m.def("dequant_q6_k(Tensor q_weight, Tensor scales, Tensor q8_data, Tensor q2_data) -> Tensor");

    // IQ format dequantizations
    m.def("dequant_iq2_xxs(Tensor q_weight, Tensor scales) -> Tensor");
    m.def("dequant_iq2_xs(Tensor q_weight, Tensor scales) -> Tensor");
    m.def("dequant_iq3_xxs(Tensor q_weight, Tensor scales) -> Tensor");
    m.def("dequant_iq4_nl(Tensor q_weight, Tensor scales) -> Tensor");
    m.def("dequant_iq4_xs(Tensor q_weight, Tensor scales) -> Tensor");

    // Quantized matmul operations
    m.def("quantized_matmul(Tensor A, Tensor B, Tensor scales_A, Tensor scales_B, str quant_format) -> Tensor");

    // RoPE operations
    m.def("rope_forward(Tensor x, Tensor cos, Tensor sin, int head_dim) -> Tensor");

    // Utility operations
    m.def("block_scale_apply(Tensor x, Tensor scales, int block_size) -> Tensor");
    m.def("tensor_slice(Tensor x, int start_dim, int end_dim, int start_idx, int end_idx) -> Tensor");
}
```

## Operation Implementations

### Dequantization Operation

```cpp
// src/csrc/ops/dequant_ops.cpp

#include "kernels/dequant_kernels.h"
#include "dispatchers/kernel_selector.h"

at::Tensor dequant_q4_k_m_kernel(
    const at::Tensor& q_weight,
    const at::Tensor& scales
) {
    // Validate inputs
    TORCH_CHECK(q_weight.device().type() == at::kXPU, "q_weight must be on XPU");
    TORCH_CHECK(scales.device().type() == at::kXPU, "scales must be on XPU");

    // Get kernel selector
    auto& selector = KernelSelector::instance();
    auto kernel = selector.select_dequant_kernel("Q4_K_M");

    // Launch SYCL kernel
    auto output = at::empty({q_weight.size(0) * 32}, q_weight.options());

    kernel->launch(
        q_weight.data_ptr<uint8_t>(),
        scales.data_ptr<float>(),
        output.data_ptr<float>(),
        q_weight.size(0)
    );

    return output;
}

// Registration macro
#define REGISTER_DEQUANT_OP(name, kernel_fn) \
    m.def(#name, kernel_fn);

void register_dequant_ops(pybind11::module& m) {
    REGISTER_DEQUANT_OP(dequant_q4_0, dequant_q4_0_kernel);
    REGISTER_DEQUANT_OP(dequant_q4_1, dequant_q4_1_kernel);
    REGISTER_DEQUANT_OP(dequant_q5_0, dequant_q5_0_kernel);
    REGISTER_DEQUANT_OP(dequant_q5_1, dequant_q5_1_kernel);
    REGISTER_DEQUANT_OP(dequant_q8_0, dequant_q8_0_kernel);
    REGISTER_DEQUANT_OP(dequant_q8_1, dequant_q8_1_kernel);
    REGISTER_DEQUANT_OP(dequant_q2_k, dequant_q2_k_kernel);
    REGISTER_DEQUANT_OP(dequant_q3_k, dequant_q3_k_kernel);
    REGISTER_DEQUANT_OP(dequant_q4_k, dequant_q4_k_kernel);
    REGISTER_DEQUANT_OP(dequant_q5_k, dequant_q5_k_kernel);
    REGISTER_DEQUANT_OP(dequant_q6_k, dequant_q6_k_kernel);
    REGISTER_DEQUANT_OP(dequant_iq2_xxs, dequant_iq2_xxs_kernel);
    REGISTER_DEQUANT_OP(dequant_iq2_xs, dequant_iq2_xs_kernel);
    REGISTER_DEQUANT_OP(dequant_iq3_xxs, dequant_iq3_xxs_kernel);
    REGISTER_DEQUANT_OP(dequant_iq4_nl, dequant_iq4_nl_kernel);
    REGISTER_DEQUANT_OP(dequant_iq4_xs, dequant_iq4_xs_kernel);
}
```

### Quantized MatMul Operation

```cpp
// src/csrc/ops/matmul_ops.cpp

#include "kernels/matmul_kernels.h"
#include "dispatchers/kernel_selector.h"

at::Tensor quantized_matmul_kernel(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& scales_A,
    const at::Tensor& scales_B,
    const std::string& quant_format
) {
    // Validate inputs
    TORCH_CHECK(A.device().type() == at::kXPU, "A must be on XPU");
    TORCH_CHECK(B.device().type() == at::kXPU, "B must be on XPU");

    // Get kernel selector
    auto& selector = KernelSelector::instance();
    auto kernel = selector.select_matmul_kernel(quant_format);

    // Determine output shape
    int M = A.size(0);
    int N = B.size(1);
    int K = A.size(1);

    auto output = at::empty({M, N}, A.options().dtype(at::kFloat));

    // Launch SYCL kernel
    kernel->launch(
        A.data_ptr(),
        B.data_ptr(),
        scales_A.data_ptr<float>(),
        scales_B.data_ptr<float>(),
        output.data_ptr<float>(),
        M, N, K
    );

    return output;
}
```

## Kernel Selector

### Runtime Kernel Selection

```cpp
// src/csrc/dispatchers/kernel_selector.cpp

#include "xmx_features.h"

class KernelSelector {
public:
    static KernelSelector& instance() {
        static KernelSelector inst;
        return inst;
    }

    DequantKernel* select_dequant_kernel(const std::string& format) {
        auto caps = XMXDetector::detect_capabilities();

        if (format == "Q4_K_M") {
            if (caps.supports_int4 && caps.xmx_int8_width >= 512) {
                return &direct_int4_dequant_kernel;  // B70 optimized
            }
            return &standard_q4_k_m_dequant_kernel;
        }
        // ... more format-specific selection
    }

    MatmulKernel* select_matmul_kernel(const std::string& format) {
        auto caps = XMXDetector::detect_capabilities();

        if (format == "Q4_K_M" && caps.supports_mixed_precision_gemm) {
            return &xmx_int4_matmul_kernel;  // B70 direct INT4 matmul
        }
        return &block_scaled_matmul_kernel;
    }

private:
    KernelSelector() : capabilities_(XMXDetector::detect_capabilities()) {}
    XMXCapabilities capabilities_;
};
```

## Build Configuration

```cmake
# src/csrc/CMakeLists.txt

cmake_minimum_required(VERSION 3.18)
project(xpu_gguf_plugin VERSION 1.0.0 LANGUAGES CXX)

# PyTorch extension
find_package(Torch REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

# SYCL compiler
set(CMAKE_CXX_COMPILER "dpcpp")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsycl -fsycl-targets=spir64_gen")

# Source files
set(SOURCES
    extension.cpp
    torch_library.cpp
    ops/dequant_ops.cpp
    ops/matmul_ops.cpp
    ops/rope_ops.cpp
    ops/utils_ops.cpp
    dispatchers/kernel_selector.cpp
    dispatchers/xmx_detector.cpp
    memory/xpu_allocator.cpp
    memory/stream_manager.cpp
)

# Build shared library
add_library(xpu_gguf_plugin SHARED ${SOURCES})
target_link_libraries(xpu_gguf_plugin ${TORCH_LIBRARIES})
target_include_directories(xpu_gguf_plugin PRIVATE include)

# Install
install(TARGETS xpu_gguf_plugin DESTINATION lib)
```
