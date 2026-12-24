"""Edit layer (Part II): records, patch table, lifetimes, ledger, bake.

The package depends on nothing below it in the package graph; ``ExecPoint``
is referenced only as a string annotation so ``edits`` never imports
``exec`` at runtime (see records.py).
"""

from .bake import BakeResult, bake_record
from .chain import Chain, ChainLink, apply_chain
from .ledger import EditLedger, describe
from .lifetime import expire_records, should_expire
from .patch_export import decode_patch_block, export_patch, load_patch
from .patch_table import PatchTable
from .records import EditOp, EditRecord, EditScope, Lifetime
from .rules import RuleEngine, TampRule
from .recipe import Direction, Patch, parse_part, part_name
from .surgery import Surgery, remove_direction, scale_parts
from .script import load_script, record_from_dict, record_to_dict, save_script

__all__ = [
    "EditOp",
    "EditScope",
    "Lifetime",
    "EditRecord",
    "PatchTable",
    "EditLedger",
    "describe",
    "should_expire",
    "expire_records",
    "BakeResult",
    "bake_record",
    "Chain",
    "ChainLink",
    "apply_chain",
    "RuleEngine",
    "TampRule",
    "save_script",
    "load_script",
    "record_to_dict",
    "record_from_dict",
    "export_patch",
    "load_patch",
    "decode_patch_block",
    "Surgery",
    "Patch",
    "Direction",
    "parse_part",
    "part_name",
    "remove_direction",
    "scale_parts",
]
