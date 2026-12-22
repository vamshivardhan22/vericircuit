"""Folded k x k PyTorch <-> Z3/MILP compiler (Milestone B)."""

from vericircuit.lowering.bounds import (
    IBPBounds,
    JumpReLUStatus,
    PruningStats,
    propagate_ibp_bounds,
)
from vericircuit.lowering.folding import (
    FoldedVirtualGraph,
    SparseEdgeBlock,
    UnfoldedTranscoderGraph,
    fold_transcoder_graph,
    jump_relu_torch,
)
from vericircuit.lowering.milp_encoder import (
    MILPSolveResult,
    eval_point_milp,
    falsify_milp,
)
from vericircuit.lowering.smt_encoder import (
    SMTEncoding,
    SMTSolveResult,
    encode_exact_jumprelu,
    encode_folded_graph_z3,
    eval_point_z3,
    falsify_z3,
    to_z3_real,
    z3_val_to_float,
)

__all__ = [
    "FoldedVirtualGraph",
    "IBPBounds",
    "JumpReLUStatus",
    "MILPSolveResult",
    "PruningStats",
    "SMTEncoding",
    "SMTSolveResult",
    "SparseEdgeBlock",
    "UnfoldedTranscoderGraph",
    "encode_exact_jumprelu",
    "encode_folded_graph_z3",
    "eval_point_milp",
    "eval_point_z3",
    "falsify_milp",
    "falsify_z3",
    "fold_transcoder_graph",
    "jump_relu_torch",
    "propagate_ibp_bounds",
    "to_z3_real",
    "z3_val_to_float",
]
