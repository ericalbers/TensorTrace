"""GGUF-compatible sidecar patch export (phase 10).

Writes the original value, the override, and the quantization metadata so
llama.cpp-style tools can apply the same override-after-dequantize semantics
(Part II section 15). Not implemented yet.
"""
