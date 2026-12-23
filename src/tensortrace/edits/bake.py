"""'Bake into block' in-memory re-quantization (phase 10).

Re-quantizes the affected block in memory so the edit participates in the
block's scale arithmetic (Part II section 10.1). Lossy; original block bytes
are retained in the ledger for exact revert. Not implemented yet.
"""
