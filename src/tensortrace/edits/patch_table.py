"""PatchTable — sparse (tensor, index) -> EditRecord map (phase 8).

Contract in ARCHITECTURE.md Appendix A.3: lookup happens after dequantization
and before the consuming operation; ``apply()`` substitutes overrides in a
dequantized slice without touching quantized bytes. Not implemented yet.
"""
