"""
GGUF weight loader for vllm-xpu-gguf-plugin.

Parses GGUF binary format and loads model weights onto Intel XPU
hardware using the optimal SYCL kernels determined by the kernel selector.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class GGUFHeader:
    """GGUF file header."""
    magic: str = ""
    version: int = 0
    tensor_count: int = 0
    kv_count: int = 0
    tensor_offset: int = 0

    @classmethod
    def parse(cls, data: bytes) -> "GGUFHeader":
        """Parse GGUF header from raw bytes."""
        header = cls()

        # Read magic
        if len(data) < 4:
            raise ValueError("GGUF file too small for magic")
        header.magic = data[:4].decode("ascii", errors="replace")

        if header.magic != "GGUF":
            raise ValueError(f"Invalid GGUF magic: {header.magic} (expected 'GGUF')")

        # Read version
        if len(data) < 8:
            raise ValueError("GGUF file too small for version")
        header.version = struct.unpack("<I", data[4:8])[0]

        if header.version < 2:
            raise ValueError(f"Unsupported GGUF version: {header.version} (minimum 2)")

        # Read counts and offset
        if len(data) < 28:
            raise ValueError("GGUF file too small for counts")

        header.tensor_count = struct.unpack("<Q", data[8:16])[0]
        header.kv_count = struct.unpack("<Q", data[16:24])[0]
        header.tensor_offset = struct.unpack("<Q", data[24:32])[0]

        return header


@dataclass
class GGUFTensorInfo:
    """Information about a single GGUF tensor."""
    name: str = ""
    n_dims: int = 0
    shape: List[int] = field(default_factory=list)
    tensor_type: int = 0
    offset: int = 0
    size_bytes: int = 0

    @property
    def num_elements(self) -> int:
        """Total number of elements in the tensor."""
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def dtype_name(self) -> str:
        """Human-readable dtype name."""
        from .quantization import QuantizationDetector
        detector = QuantizationDetector()
        qf = detector.detect_from_tensor_type(self.tensor_type)
        return qf.value


class GGUFWeightLoader:
    """
    Loads GGUF model weights onto Intel XPU.

    Handles GGUF binary parsing, tensor extraction, dequantization,
    and weight placement on XPU memory.
    """

    def __init__(
        self,
        xpu_detector=None,
        kernel_selector=None,
        tensor_mapper=None,
        quantization_detector=None,
        config=None,
    ):
        self.xpu_detector = xpu_detector
        self.kernel_selector = kernel_selector
        self.tensor_mapper = tensor_mapper
        self.quantization_detector = quantization_detector
        self.config = config

        self._header: Optional[GGUFHeader] = None
        self._tensor_infos: List[GGUFTensorInfo] = []
        self._kv_pairs: Dict[str, Any] = {}
        self._file_path: Optional[str] = None

    def load(self, file_path: str) -> bool:
        """
        Load a GGUF model file.

        Args:
            file_path: Path to the GGUF file.

        Returns:
            True if loaded successfully.
        """
        self._file_path = file_path

        try:
            with open(file_path, "rb") as f:
                # Read header (first 32 bytes)
                header_data = f.read(32)
                self._header = GGUFHeader.parse(header_data)

                logger.info(
                    "Loaded GGUF file: %s (v%d, %d tensors, %d KV pairs)",
                    file_path, self._header.version,
                    self._header.tensor_count, self._header.kv_count,
                )

                # Read KV pairs
                self._read_kv_pairs(f)

                # Read tensor info headers
                self._read_tensor_headers(f)

                return True

        except Exception as e:
            logger.error("Failed to load GGUF file %s: %s", file_path, e)
            return False

    def _read_kv_pairs(self, f) -> None:
        """Read key-value pairs from the GGUF file."""
        for _ in range(self._header.kv_count):
            try:
                # Read key (length-prefixed string)
                key_len = struct.unpack("<I", f.read(4))[0]
                key = f.read(key_len).decode("utf-8")

                # Read value type (uint32)
                value_type = struct.unpack("<I", f.read(4))[0]

                # Read value based on type
                value = self._read_gguf_value(f, value_type)

                self._kv_pairs[key] = value
            except Exception as e:
                logger.warning("Failed to read KV pair: %s", e)
                break

    def _read_gguf_value(self, f, value_type: int) -> Any:
        """Read a GGUF value based on its type code."""
        # GGUF value types
        GGUF_BOOL = 0
        GGUF_UINT8 = 1
        GGUF_INT8 = 2
        GGUF_UINT16 = 3
        GGUF_INT16 = 4
        GGUF_UINT32 = 5
        GGUF_INT32 = 6
        GGUF_UINT64 = 7
        GGUF_INT64 = 8
        GGUF_FLOAT32 = 9
        GGUF_FLOAT64 = 10
        GGUF_STRING = 11
        GGUF_ARRAY = 12
        GGUF_BOOL_ARRAY = 13
        GGUF_UINT8_ARRAY = 14
        GGUF_INT8_ARRAY = 15
        GGUF_UINT16_ARRAY = 16
        GGUF_INT16_ARRAY = 17
        GGUF_UINT32_ARRAY = 18
        GGUF_INT32_ARRAY = 19
        GGUF_UINT64_ARRAY = 20
        GGUF_INT64_ARRAY = 21
        GGUF_FLOAT32_ARRAY = 22
        GGUF_FLOAT64_ARRAY = 23
        GGUF_STRING_ARRAY = 24

        type_map = {
            GGUF_BOOL: ("?", 1),
            GGUF_UINT8: ("B", 1),
            GGUF_INT8: ("b", 1),
            GGUF_UINT16: ("<H", 2),
            GGUF_INT16: ("<h", 2),
            GGUF_UINT32: ("<I", 4),
            GGUF_INT32: ("<i", 4),
            GGUF_UINT64: ("<Q", 8),
            GGUF_INT64: ("<q", 8),
            GGUF_FLOAT32: ("<f", 4),
            GGUF_FLOAT64: ("<d", 8),
        }

        if value_type in type_map:
            fmt, size = type_map[value_type]
            return struct.unpack(fmt, f.read(size))[0]

        elif value_type == GGUF_STRING:
            str_len = struct.unpack("<Q", f.read(8))[0]
            return f.read(str_len).decode("utf-8")

        elif value_type == GGUF_ARRAY:
            arr_type = struct.unpack("<I", f.read(4))[0]
            arr_len = struct.unpack("<Q", f.read(8))[0]
            # Read array elements
            elements = []
            for _ in range(arr_len):
                elements.append(self._read_gguf_value(f, arr_type))
            return elements

        else:
            logger.warning("Unknown GGUF value type: %d", value_type)
            return None

    def _read_tensor_headers(self, f) -> None:
        """Read tensor info headers from the GGUF file."""
        for i in range(self._header.tensor_count):
            try:
                # Read name (length-prefixed string)
                name_len = struct.unpack("<I", f.read(4))[0]
                name = f.read(name_len).decode("utf-8")

                # Read number of dimensions
                n_dims = struct.unpack("<I", f.read(4))[0]

                # Read shape
                shape = []
                for _ in range(n_dims):
                    dim = struct.unpack("<Q", f.read(8))[0]
                    shape.append(dim)

                # Read tensor type
                tensor_type = struct.unpack("<I", f.read(4))[0]

                # Calculate tensor size
                num_elements = 1
                for dim in shape:
                    num_elements *= dim

                # Get bytes per element based on tensor type
                from .quantization import QuantizationDetector
                detector = QuantizationDetector()
                qf = detector.detect_from_tensor_type(tensor_type)
                bpe = detector.get_bits_per_element(qf)
                size_bytes = int(num_elements * bpe / 8)

                # Read tensor offset
                offset = struct.unpack("<Q", f.read(8))[0]

                tensor_info = GGUFTensorInfo(
                    name=name,
                    n_dims=n_dims,
                    shape=shape,
                    tensor_type=tensor_type,
                    offset=offset,
                    size_bytes=size_bytes,
                )
                self._tensor_infos.append(tensor_info)

            except Exception as e:
                logger.warning("Failed to read tensor header %d: %s", i, e)
                break

    def get_tensor_info(self, tensor_name: str) -> Optional[GGUFTensorInfo]:
        """Get tensor info by name."""
        for info in self._tensor_infos:
            if info.name == tensor_name:
                return info
        return None

    def get_all_tensor_names(self) -> List[str]:
        """Get all tensor names in the GGUF file."""
        return [info.name for info in self._tensor_infos]

    def get_model_metadata(self) -> Dict[str, Any]:
        """
        Extract model metadata from GGUF KV pairs.

        Returns:
            Dictionary of model metadata.
        """
        metadata = {}

        # Common GGUF metadata keys
        metadata_keys = [
            "general.architecture",
            "general.name",
            "general.file_type",
            "general.quantization_version",
            "general.size_label",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.scores",
            "tokenizer.ggml.token_type",
        ]

        for key in metadata_keys:
            if key in self._kv_pairs:
                metadata[key] = self._kv_pairs[key]

        # Extract architecture
        arch = self._kv_pairs.get("general.architecture", "unknown")
        metadata["architecture"] = arch

        # Extract file type (quantization)
        file_type = self._kv_pairs.get("general.file_type", 0)
        metadata["file_type"] = file_type

        # Extract tokenization info
        if "tokenizer.ggml.tokens" in self._kv_pairs:
            tokens = self._kv_pairs["tokenizer.ggml.tokens"]
            if isinstance(tokens, list):
                metadata["vocab_size"] = len(tokens)

        return metadata

    def get_tensor_data(self, tensor_name: str) -> Optional[bytes]:
        """
        Read raw tensor data from the GGUF file.

        Args:
            tensor_name: Name of the tensor.

        Returns:
            Raw tensor data bytes, or None if not found.
        """
        info = self.get_tensor_info(tensor_name)
        if not info:
            return None

        try:
            with open(self._file_path, "rb") as f:
                f.seek(info.offset)
                return f.read(info.size_bytes)
        except Exception as e:
            logger.error("Failed to read tensor data for %s: %s", tensor_name, e)
            return None

    def estimate_vram_usage(self) -> Dict[str, float]:
        """
        Estimate VRAM usage for loading this model.

        Returns:
            Dictionary with memory estimates.
        """
        total_bytes = sum(info.size_bytes for info in self._tensor_infos)
        total_gb = total_bytes / (1024 ** 3)

        # Add KV cache estimate
        num_layers = self._kv_pairs.get("llama.block_count",
                          self._kv_pairs.get("n_layer", 32))
        hidden_size = self._kv_pairs.get("llama.embedding_length",
                           self._kv_pairs.get("n_embd", 4096))
        num_kv_heads = self._kv_pairs.get("llama.attention.head_count_kv",
                                self._kv_pairs.get("n_kv_heads", 8))

        # Per-token KV cache (FP16)
        kv_per_token = num_layers * 2 * hidden_size * num_kv_heads * 2
        kv_cache_gb = kv_per_token / (1024 ** 3)

        return {
            "weights_gb": round(total_gb, 2),
            "kv_cache_per_token_gb": round(kv_cache_gb, 6),
            "total_estimated_gb": round(total_gb * 1.2 + kv_cache_gb, 2),
        }
