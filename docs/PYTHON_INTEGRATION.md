# Python Integration & Weight Mapping Layer

This document describes the Python layer that bridges GGUF model files with vLLM's internal architecture, handling weight parsing, tensor mapping, and plugin registration.

**See [ROADMAP.md](../ROADMAP.md) for Phase 3 (Plugin Integration & Model Loading) and the complete development lifecycle.**

## Directory Structure

```
src/python/
├── __init__.py
├── plugin.py                    # vLLM plugin entry point & registration
├── gguf_parser.py               # GGUF binary format parser
├── weight_loader.py             # Weight loading & placement on XPU
├── tensor_mapper.py             # GGUF tensor name → vLLM tensor name mapping
├── architecture_trees.py        # Architecture-specific tensor tree definitions
├── quantization_registry.py     # Quantization format registry & selection
├── model_config.py              # Model configuration extraction from GGUF
├── rope_handler.py              # RoPE scaling implementation
├── kv_cache_manager.py          # XPU-optimized KV cache management
└── utils/
    ├── xpu_memory.py            # XPU memory utilities
    ├── dtype_mapping.py         # GGUF dtype → PyTorch dtype mapping
    └── logging.py               # Plugin logging utilities
```

## Plugin Registration

### Entry Point

```python
# src/python/plugin.py

from vllm.plugins import register_plugin

class XPUggufPlugin:
    """vLLM plugin for GGUF model execution on Intel XPU."""

    PLUGIN_NAME = "xpu_gguf"
    PLUGIN_VERSION = "1.0.0"

    def __init__(self):
        self._weight_loader = None
        self._quantization_registry = None

    def register(self):
        """Register all plugin components with vLLM."""
        # Register weight loader for GGUF models
        register_plugin(
            "weight_loader",
            self._weight_loader,
            condition=lambda config: config.model_config.quantization == "GGUF"
        )

        # Register quantization formats
        register_plugin(
            "quantization",
            self._quantization_registry,
            condition=lambda config: config.model_config.quantization == "GGUF"
        )

        # Register XPU device support
        register_plugin(
            "device",
            "xpu",
            condition=lambda config: config.device_config.device == "xpu"
        )
```

## GGUF Binary Parser

### GGUF Format Specification

```python
# src/python/gguf_parser.py

class GGUFHeader:
    """Parsed GGUF file header metadata."""
    format_version: int           # GGUF format version (1, 2, 3)
    tensor_count: int             # Number of tensors
    kv_count: int                 # Number of key-value pairs
    tensors: list[TensorInfo]     # List of tensor metadata
    metadata: dict[str, Any]      # Model metadata (architecture, vocab, etc.)

class TensorInfo:
    """Metadata for a single tensor in the GGUF file."""
    name: str                     # Tensor name (e.g., "model.layers.0.attn.q.weight")
    shape: list[int]              # Tensor shape
    dtype: GGUFDataType           # Quantization format (Q4_K_M, Q8_0, etc.)
    offset: int                   # Byte offset in file
    size: int                     # Size in bytes
    n_dims: int                   # Number of dimensions

class GGUFDataType:
    """GGUF data type enumeration."""
    F32 = "F32"
    F16 = "F16"
    BF16 = "BF16"
    Q4_0 = "Q4_0"
    Q4_1 = "Q4_1"
    Q5_0 = "Q5_0"
    Q5_1 = "Q5_1"
    Q8_0 = "Q8_0"
    Q8_1 = "Q8_1"
    Q2_K = "Q2_K"
    Q3_K = "Q3_K"
    Q4_K = "Q4_K"
    Q5_K = "Q5_K"
    Q6_K = "Q6_K"
    IQ2_XXS = "IQ2_XXS"
    IQ2_XS = "IQ2_XS"
    IQ3_XXS = "IQ3_XXS"
    IQ4_NL = "IQ4_NL"
    IQ4_XS = "IQ4_XS"
    FP8_E4M3 = "FP8_E4M3"
    FP8_E5M2 = "FP8_E5M3"
    FP4_E2M1 = "FP4_E2M1"
```

### Parser Implementation

```python
class GGUFParser:
    """Parses GGUF binary files and extracts tensor metadata."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.header = None
        self._parse_header()

    def _parse_header(self):
        """Parse GGUF magic number, version, and metadata."""
        with open(self.model_path, 'rb') as f:
            magic = f.read(4)
            if magic != b'GGUF':
                raise ValueError(f"Invalid GGUF magic: {magic}")

            version = struct.unpack('<I', f.read(4))[0]
            tensor_count = struct.unpack('<Q', f.read(8))[0]
            kv_count = struct.unpack('<Q', f.read(8))[0]

            # Parse key-value metadata
            metadata = {}
            for _ in range(kv_count):
                key = f.read(self._read_string_length(f)).decode('utf-8')
                value_type = struct.unpack('<I', f.read(4))[0]
                value = self._read_value(f, value_type)
                metadata[key] = value

            # Parse tensor info
            tensors = []
            for _ in range(tensor_count):
                name = f.read(self._read_string_length(f)).decode('utf-8')
                n_dims = struct.unpack('<I', f.read(4))[0]
                shape = [struct.unpack('<Q', f.read(8))[0] for _ in range(n_dims)]
                dtype = struct.unpack('<I', f.read(4))[0]
                offset = struct.unpack('<Q', f.read(8))[0]
                tensors.append(TensorInfo(name, shape, dtype, offset, ...))

            self.header = GGUFHeader(version, tensor_count, kv_count, tensors, metadata)

    def get_tensor_data(self, tensor_name: str) -> bytes:
        """Read raw tensor data from the GGUF file."""
        tensor_info = self._find_tensor(tensor_name)
        with open(self.model_path, 'rb') as f:
            f.seek(tensor_info.offset)
            return f.read(tensor_info.size)
```

## Weight Loader

### XPU Weight Placement

```python
# src/python/weight_loader.py

class XPUggufWeightLoader:
    """Loads GGUF weights directly onto XPU device memory."""

    def __init__(self, device: str = "xpu"):
        self.device = device
        self._tensor_mapper = TensorMapper()

    def load_weights(self, model: nn.Module, gguf_parser: GGUFParser):
        """Load all GGUF weights into the model on XPU."""
        for tensor_info in gguf_parser.header.tensors:
            # Map GGUF tensor name to vLLM parameter name
            vllm_name = self._tensor_mapper.map(tensor_info.name)
            if vllm_name is None:
                continue  # Skip unmapped tensors (e.g., rope freqs)

            # Read raw tensor data
            raw_data = gguf_parser.get_tensor_data(tensor_info.name)

            # Place directly on XPU in quantized format
            xpu_tensor = self._place_on_xpu(raw_data, tensor_info)

            # Register as model parameter
            self._assign_to_model(model, vllm_name, xpu_tensor)

    def _place_on_xpu(self, raw_data: bytes, tensor_info: TensorInfo) -> torch.Tensor:
        """Place quantized tensor data directly on XPU device."""
        # Create XPU tensor from raw bytes (no host-side dequantization)
        xpu_tensor = torch.frombuffer(
            bytearray(raw_data),
            dtype=self._gguf_dtype_to_torch(tensor_info.dtype),
            device=self.device
        )
        return xpu_tensor.reshape(tensor_info.shape)
```

## Architecture Tree Mapper

### Tensor Name Mapping

```python
# src/python/tensor_mapper.py

class TensorMapper:
    """Maps GGUF tensor names to vLLM internal parameter names."""

    def __init__(self):
        self._mappings = {}
        self._load_mappings()

    def map(self, gguf_name: str) -> Optional[str]:
        """Map a GGUF tensor name to vLLM parameter name."""
        # Try exact match first
        if gguf_name in self._mappings:
            return self._mappings[gguf_name]

        # Try architecture-specific mapping
        architecture = self._detect_architecture(gguf_name)
        if architecture in self._mappings:
            return self._mappings[architecture].get(gguf_name)

        # Try fuzzy matching
        return self._fuzzy_match(gguf_name)

    def _detect_architecture(self, tensor_name: str) -> str:
        """Detect model architecture from tensor naming pattern."""
        if "model.layers" in tensor_name and "self_attn" in tensor_name:
            return "llama"
        elif "model.layers" in tensor_name and "block_sparse_moe" in tensor_name:
            return "mixtral"
        elif "model.layers" in tensor_name and "qkv_proj" in tensor_name:
            return "gemma"
        # ... more architecture detection
```

### Architecture-Specific Mappings

```python
# src/python/architecture_trees.py

ARCHITECTURE_TREES = {
    "llama": {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.layers.{i}.self_attn.q_proj.weight": "model.layers.{i}.self_attn.q_proj.weight",
        "model.layers.{i}.self_attn.k_proj.weight": "model.layers.{i}.self_attn.k_proj.weight",
        "model.layers.{i}.self_attn.v_proj.weight": "model.layers.{i}.self_attn.v_proj.weight",
        "model.layers.{i}.self_attn.o_proj.weight": "model.layers.{i}.self_attn.o_proj.weight",
        "model.layers.{i}.mlp.gate_proj.weight": "model.layers.{i}.mlp.gate_proj.weight",
        "model.layers.{i}.mlp.up_proj.weight": "model.layers.{i}.mlp.up_proj.weight",
        "model.layers.{i}.mlp.down_proj.weight": "model.layers.{i}.mlp.down_proj.weight",
        "model.norm.weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    },
    "mixtral": {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.layers.{i}.self_attn.q_proj.weight": "model.layers.{i}.self_attn.q_proj.weight",
        "model.layers.{i}.self_attn.k_proj.weight": "model.layers.{i}.self_attn.k_proj.weight",
        "model.layers.{i}.self_attn.v_proj.weight": "model.layers.{i}.self_attn.v_proj.weight",
        "model.layers.{i}.self_attn.o_proj.weight": "model.layers.{i}.self_attn.o_proj.weight",
        "model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight": "model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight",
        # ... more Mixtral-specific mappings
    },
    # ... more architectures
}
```

## Quantization Registry

### Format Selection

```python
# src/python/quantization_registry.py

class QuantizationRegistry:
    """Registry of supported quantization formats and their kernel mappings."""

    def __init__(self):
        self._formats = {}
        self._load_formats()

    def get_kernel(self, format_name: str, device: str) -> Callable:
        """Get the appropriate SYCL kernel for a quantization format."""
        format_info = self._formats.get(format_name)
        if format_info is None:
            raise ValueError(f"Unsupported quantization format: {format_name}")

        # Select kernel based on device capabilities
        if device == "xpu":
            return format_info["xpu_kernel"]
        raise ValueError(f"Unsupported device: {device}")

    def _load_formats(self):
        """Load quantization format definitions."""
        self._formats = {
            "Q4_K_M": {
                "bits_per_element": 3.56,
                "block_size": 256,
                "scale_type": "mixed",
                "xpu_kernel": "dequant_q4_k_m",
                "xmx_optimized": True,
            },
            "Q5_K_M": {
                "bits_per_element": 4.27,
                "block_size": 256,
                "scale_type": "mixed",
                "xpu_kernel": "dequant_q5_k_m",
                "xmx_optimized": True,
            },
            # ... more formats
        }
```

## Model Configuration

### Configuration Extraction

```python
# src/python/model_config.py

class ModelConfig:
    """Extracted model configuration from GGUF metadata."""

    def __init__(self, gguf_metadata: dict):
        self.architecture = gguf_metadata.get("general.architecture", "unknown")
        self.vocab_size = gguf_metadata.get("tokenizer.ggml.tokens", [])
        self.hidden_size = gguf_metadata.get(f"{self.architecture}.embedding_length", 4096)
        self.num_layers = gguf_metadata.get(f"{self.architecture}.block_count", 32)
        self.num_heads = gguf_metadata.get(f"{self.architecture}.attention.head_count", 32)
        self.num_kv_heads = gguf_metadata.get(f"{self.architecture}.attention.head_count_kv", 8)
        self.context_length = gguf_metadata.get("tokenizer.ggml.context_length", 4096)
        self.rope_scaling = self._parse_rope_scaling(gguf_metadata)
        self.quantization = self._detect_quantization(gguf_metadata)

    def _parse_rope_scaling(self, metadata: dict) -> Optional[dict]:
        """Parse RoPE scaling configuration from GGUF metadata."""
        rope_type = metadata.get("rope.scaling.type")
        if rope_type is None:
            return None

        factor = metadata.get("rope.scaling.factor", 1.0)
        original_context = metadata.get("rope.scaling.original_context_length", 4096)

        return {
            "type": rope_type,
            "factor": factor,
            "original_context_length": original_context,
        }
```

## KV Cache Manager

### XPU-Optimized KV Cache

```python
# src/python/kv_cache_manager.py

class XPUKVCacheManager:
    """Manages KV cache on XPU device with optimized memory layout."""

    def __init__(self, num_layers: int, num_heads: int, head_dim: int, max_batch: int):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_batch = max_batch
        self._cache = None
        self._allocate_cache()

    def _allocate_cache(self):
        """Allocate KV cache on XPU device."""
        # Paged KV cache layout for optimal XPU memory access
        self._cache = torch.zeros(
            (self.num_layers, 2, self.max_batch, self.num_heads, self.head_dim),
            dtype=torch.float16,
            device="xpu"
        )

    def get_kv_cache(self, layer_idx: int, batch_indices: list[int]) -> tuple:
        """Get KV cache for specific layers and batch indices."""
        k_cache = self._cache[layer_idx, 0][batch_indices]
        v_cache = self._cache[layer_idx, 1][batch_indices]
        return k_cache, v_cache

    def update_kv_cache(self, layer_idx: int, batch_indices: list[int],
                       k_new: torch.Tensor, v_new: torch.Tensor):
        """Update KV cache with new key-value pairs."""
        self._cache[layer_idx, 0][batch_indices] = k_new
        self._cache[layer_idx, 1][batch_indices] = v_new
```
