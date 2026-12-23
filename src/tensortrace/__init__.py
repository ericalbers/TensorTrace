"""TensorTrace — a deliberately slow, single-step neural activity visualizer.

This package currently implements the specification's data-path foundation:
the read-only GGUF reader and the block-aware dequantizers (implementation
phases 0-2). The execution stepper, 3D scene, and edit layer build on top of
``tensortrace.gguf`` in later phases; see IMPLEMENTATION-PLAN.md.
"""

__version__ = "0.1.0.dev0"
