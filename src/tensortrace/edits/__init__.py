"""Edit layer package (implementation phases 8-10).

Modules planned in ARCHITECTURE.md Appendix A.1:
  patch_table.py   PatchTable — sparse (tensor, index) -> EditRecord map
  records.py       EditRecord, EditOp, EditScope, Lifetime  (implemented)
  lifetime.py      STEP / TOKEN / SESSION expiry policy
  apply.py         set / zero / scale / add / clamp application to a slice
  bake.py          "bake into block" re-quantization
  ledger.py        edit ledger, undo/redo, branching
  script.py        YAML/JSON edit-script import/export
  patch_export.py  GGUF-compatible sidecar patch writer

The single choke point these plug into — ``ExecutionStepper.read()`` — is
implemented with the stepper in phase 4; the patch table contract is in
ARCHITECTURE.md Appendix A.3.
"""

from . import records

__all__ = ["records"]
