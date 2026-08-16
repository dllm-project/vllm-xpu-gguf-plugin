# Setup & Build Guide

This document covers environment setup, build configuration, and installation for the vLLM XPU GGUF Plugin.

**See [ROADMAP.md](../ROADMAP.md) for the complete 8-phase production roadmap. This guide covers Phase 0 (Foundation & Setup) through Phase 6 (Production Deployment).**

## Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | Intel Arc Pro B60 (128 XMX cores) | Intel Arc Pro B70 (256 XMX cores) |
| RAM | 32 GB | 64 GB+ |
| Storage | 50 GB SSD | 100 GB NVMe |
| PCIe | Gen4 x16 | Gen5 x16 |

### Software Requirements

| Component | Version | Notes |
|-----------|---------|-------|
| Intel oneAPI Base Toolkit | 2024.1+ | Required for SYCL/DPC++ compiler |
| Intel oneAPI DPC++/C++ Compiler | 2024.1+ | SYCL kernel compilation |
| Intel Level Zero Runtime | 1.17+ | GPU driver & runtime |
| Python | 3.10+ | Plugin development |
| PyTorch | 2.3+ with XPU support | Must include XPU backend |
| vLLM | 0.5+ | Plugin host framework |
| CMake | 3.18+ | Build system |
| GCC | 11+ | C++ compilation |
| pip | latest | Python package management |

## Environment Setup

### 1. Install Intel oneAPI Toolkit

```bash
# Download and install Intel oneAPI Base Toolkit
wget https://registrationcenter-download.intel.com/akdlm/IRC_NAS/94a1569f-94a6-449c-b24a-15c6c5e5c5e5/l_oneapi-basekit-2024.1.0.565_offline.sh
chmod +x l_oneapi-basekit-2024.1.0.565_offline.sh
sudo ./l_oneapi-basekit-2024.1.0.565_offline.sh

# Source the environment
source /opt/intel/oneapi/setvars.sh
```

### 2. Install Intel GPU Drivers

```bash
# Install Intel Level Zero runtime and GPU drivers
sudo apt-get install -y intel-level-zero-gpu level-zero

# Verify GPU detection
zeinfo
```

### 3. Create Python Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with XPU support
pip install torch --index-url https://download.pytorch.org/whl/xpu

# Install vLLM
pip install vllm

# Verify XPU availability
python -c "import torch; print(torch.xpu.is_available())"
```

### 4. Install Development Dependencies

```bash
# Install build tools
pip install cmake numpy pytest pybind11

# Install vLLM development dependencies
pip install -e vllm[dev]
```

## Build Process

### 1. Clone Repository

```bash
git clone https://github.com/your-org/vllm-xpu-gguf-plugin.git
cd vllm-xpu-gguf-plugin
```

### 2. Configure Build

```bash
# Set environment variables
export ONEAPI_ROOT=/opt/intel/oneapi
export CXX=dpcpp
export CFLAGS="-fsycl -fsycl-targets=spir64_gen"
export LDFLAGS="-fsycl"

# Configure CMake
mkdir build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPU_ARCH=xe-hpg-core \
    -DENABLE_XMX_OPTIMIZATION=ON
```

### 3. Build Plugin

```bash
# Build SYCL kernels
cmake --build . -j$(nproc)

# Build Python extension
cd ../src/python
pip install -e .

# Build C++ extension
cd ../csrc
python setup.py build_ext --inplace
```

### 4. Verify Installation

```bash
# Test SYCL kernel compilation
python -c "from xpu_gguf_plugin import version; print(version())"

# Test XPU availability
python -c "import torch; print(torch.xpu.is_available())"

# Run quick smoke test
python tests/smoke_test.py
```

## Build Configuration Options

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `CMAKE_BUILD_TYPE` | Release | Build type (Debug, Release, RelWithDebInfo) |
| `GPU_ARCH` | xe-hpg-core | GPU architecture target (xe-hpg-core, xe-hpg) |
| `ENABLE_XMX_OPTIMIZATION` | ON | Enable XMX matrix engine optimization |
| `ENABLE_B70_TARGETS` | OFF | Enable Battlemage-specific optimizations |
| `ENABLE_DEBUG_KERNELS` | OFF | Enable debug assertions in kernels |
| `ENABLE_PROFILING` | OFF | Enable SYCL kernel profiling |
| `PYTHON_VERSION` | 3.10 | Python version for extension binding |

### Build Profiles

```bash
# Development build (fast iteration)
cmake .. -DCMAKE_BUILD_TYPE=Debug -DENABLE_DEBUG_KERNELS=ON

# Production build (optimized)
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_XMX_OPTIMIZATION=ON

# B70-specific build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_B70_TARGETS=ON

# Profiling build
cmake .. -DCMAKE_BUILD_TYPE=Release -DENABLE_PROFILING=ON
```

## Wheel Packaging

### Build Wheel

```bash
# Build Python wheel
cd src/python
python setup.py bdist_wheel

# Build C++ extension wheel
cd ../csrc
python setup.py bdist_wheel

# Combine wheels
cd ../../
python scripts/combine_wheels.py
```

### Install from Wheel

```bash
# Install wheel
pip install dist/xpu_gguf_plugin-1.0.0-py3-none-any.whl

# Verify installation
python -c "from xpu_gguf_plugin import version; print(version())"
```

## Troubleshooting

### Common Issues

#### SYCL Compiler Not Found

```bash
# Ensure oneAPI environment is sourced
source /opt/intel/oneapi/setvars.sh

# Verify compiler
dpcpp --version
```

#### XPU Device Not Detected

```bash
# Check Level Zero runtime
zeinfo

# Check GPU driver
lspci | grep -i vga

# Verify PyTorch XPU
python -c "import torch; print(torch.xpu.is_available())"
```

#### Kernel Compilation Errors

```bash
# Check SYCL flags
echo $CFLAGS

# Verify target architecture
dpcpp -Xs -device=help
```

#### Memory Allocation Failures

```bash
# Check available XPU memory
python -c "import torch; print(torch.xpu.mem_get_info())"

# Reduce batch size or model size
```
