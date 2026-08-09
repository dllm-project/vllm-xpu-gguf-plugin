**Yes, it is technically possible** to code or extend a GGUF integration plugin for vLLM on Intel XPU (such as the Arc Pro B60/B70), but you would be facing a **massive engineering undertaking** rather than a simple configuration fix.

To make a custom plugin work, you have to bridge three entirely separate technology stacks that do not natively talk to each other: **vLLM's plugin architecture**, **Intel’s SYCL/oneAPI runtime**, and **GGML's low-bit quantized tensor layout**.

---

### What a Custom Plugin Would Require

If you decided to build a `vllm-xpu-gguf-plugin`, you would have to write custom implementations for each of the following layers:

1. **The Weight Parser & Loader (Python):**
* You would need to parse the binary GGUF format (metadata, tensor names, shapes) and map them into vLLM's weight loading structures. While `vllm-gguf-plugin` handles this for CUDA, those backend loaders assume CUDA tensor allocation routines.


2. **Custom SYCL Dequantization Kernels (C++ / DPC++):**
* This is the hardest bottleneck. When a GGUF model executes (e.g., `Q4_K_M` or `Q5_K_M`), the weights must be dequantized on-the-fly or multiplied directly using specialized kernels.
* You would have to write custom **SYCL / Level Zero kernels** optimized for Intel’s Xe-HPG / Battlemage architecture (targeting the B60/B70's **XMX matrix engines**) to perform the math for formats like `ggml-quants`.


3. **PyTorch Dispatcher Registration:**
* Following the design pattern used in `vllm-xpu-kernels`, your plugin would need to compile a custom PyTorch C++ extension (`torch.library`) that registers these new dequantization and matmul operations specifically to the `xpu` device type.



---

### Why It Doesn't Exist Yet (The Obstacles)

* **Redundant Engineering:** Intel and the open-source community generally bypass bringing GGUF to vLLM on Intel hardware because **`llama.cpp` already solved this natively via SYCL**. `llama.cpp` compiles straight to Intel's Level Zero runtime, uses the exact same GGUF weights, and fully utilizes the B60/B70's XMX hardware without needing vLLM's complex memory-scheduler overhead.
* **Maintenance Burden:** vLLM's internal tensor parallel and KV-cache management APIs change frequently. Maintaining an out-of-tree plugin that bridges GGUF tensors to XPU memory layout would require constant rewriting with every new vLLM release.

### Alternative Approach

If your goal is to use vLLM's serving framework on an Intel B60/B70, you should avoid GGUF entirely and use **native weights quantized to FP8 or MXFP4**, which *are* supported by Intel's `vllm-xpu-kernels` pipeline. If you want to use GGUF files, drop vLLM and use `llama.cpp` compiled with `-DGGML_SYCL=ON`.