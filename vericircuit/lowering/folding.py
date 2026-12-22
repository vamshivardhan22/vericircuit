"""Folded Virtual Graph compiler for multi-layer JumpReLU transcoders / CLTs.

Given multi-layer transcoder weights (W_enc, W_dec, b_enc, theta, b_dec), linear residual/skip
maps (R_step, E_in, R_out), and a readout head (W_out_raw, b_out_raw), algebraically folds:
    W_fold[(i, j)] = W_enc[j] @ E_in[j] @ (sum_{t=i}^{j-1} Phi_{t->j} @ W_dec[(i, t)])
into compact sparse `k_j x k_i` feature-to-feature edge matrices (exact `k x k` for uniform k).

`d_model` is completely eliminated prior to Z3/MILP lowering: downstream solvers see ONLY
feature-space variables of dimension `k_j` (never `d_model`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

LinearOp = Union[None, torch.Tensor]  # None = Identity; [d_model] = diag scale; [d_model, d_model] = dense


def _apply_linear_op_vec(op: LinearOp, x: torch.Tensor) -> torch.Tensor:
    if op is None:
        return x
    op64 = op.to(torch.float64)
    if op64.ndim == 1:
        return op64 * x
    if op64.ndim == 2:
        return op64 @ x
    raise ValueError(f"Expected LinearOp ndim 1 or 2, got shape {tuple(op64.shape)}.")


def _apply_linear_op_mat(op: LinearOp, mat: torch.Tensor) -> torch.Tensor:
    """Applies linear map `op` on the left to matrix `mat` [d_model, k]."""
    if op is None:
        return mat
    op64 = op.to(torch.float64)
    if op64.ndim == 1:
        return op64.unsqueeze(1) * mat
    if op64.ndim == 2:
        return op64 @ mat
    raise ValueError(f"Expected LinearOp ndim 1 or 2, got shape {tuple(op64.shape)}.")


def _apply_left_linear_op(W_left: torch.Tensor, op: LinearOp) -> torch.Tensor:
    """Computes W_left @ op without materializing a d_model x d_model matrix for identity/diag."""
    if op is None:
        return W_left
    op64 = op.to(torch.float64)
    if op64.ndim == 1:
        return W_left * op64.unsqueeze(0)
    if op64.ndim == 2:
        return W_left @ op64
    raise ValueError(f"Expected LinearOp ndim 1 or 2, got shape {tuple(op64.shape)}.")


def jump_relu_torch(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact JumpReLU: y_i = x_i if x_i > theta_i else 0."""
    x64 = x.to(torch.float64)
    th64 = theta.to(torch.float64)
    return torch.where(x64 > th64, x64, torch.zeros_like(x64))


@dataclass(frozen=True)
class SparseEdgeBlock:
    """Sparse COO storage of a folded `k_j x k_i` feature-to-feature edge matrix."""

    src_layer: int
    dst_layer: int
    shape: Tuple[int, int]         # (k_j, k_i)
    row_indices: Tuple[int, ...]   # destination feature index r in [0, k_j)
    col_indices: Tuple[int, ...]   # source feature index c in [0, k_i)
    values: Tuple[float, ...]      # nonzero folded edge weights

    @property
    def nnz(self) -> int:
        return len(self.values)

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return (self.nnz / total) if total > 0 else 0.0

    def to_dense(self) -> torch.Tensor:
        mat = torch.zeros(self.shape, dtype=torch.float64)
        if self.values:
            idx = torch.tensor([self.row_indices, self.col_indices], dtype=torch.long)
            vals = torch.tensor(self.values, dtype=torch.float64)
            mat[idx[0], idx[1]] = vals
        return mat


@dataclass
class UnfoldedTranscoderGraph:
    """Full `d_model`-dimensional multi-layer JumpReLU transcoder/CLT + linear skip/residual graph.

    Layer execution order for layers `l = 0, ..., L - 1`:
      - Input layer `l = 0` is parameterized directly by feature activations `z_0 in R^{k_0}`:
            h_0 = bg_resid[0] + b_dec[0] + W_dec[(0, 0)] @ z_0
      - For each layer `j = 1, ..., L - 1`:
            h_j_in = R_step[j - 1] @ h_{j - 1} + bg_resid[j]
            x_j    = E_in[j] @ h_j_in + e_bias[j]
            pre_j  = W_enc[j] @ x_j + b_enc[j]
            z_j    = JumpReLU(pre_j, theta[j])
            h_j    = h_j_in + b_dec[j] + sum_{i <= j} W_dec[(i, j)] @ z_i
      - Final readout:
            logits = W_out_raw @ (R_out @ h_{L - 1} + r_out_bias) + b_out_raw
            margin = max_{u in unsafe_idx} logits[u] - max_{s in safe_idx} logits[s]
    """

    d_model: int
    W_enc: Dict[int, torch.Tensor]                  # j (1..L-1) -> [k_j, d_model]
    b_enc: Dict[int, torch.Tensor]                  # j (1..L-1) -> [k_j]
    theta: Dict[int, torch.Tensor]                  # j (1..L-1) -> [k_j]
    W_dec: Dict[Tuple[int, int], torch.Tensor]      # (i, j) with i <= j -> [d_model, k_i]
    b_dec: Dict[int, torch.Tensor]                  # j (0..L-1) -> [d_model]
    R_step: Dict[int, LinearOp]                     # t (0..L-2) -> residual map h_t -> h_{t+1}_in (None = I)
    E_in: Dict[int, LinearOp]                       # j (1..L-1) -> pre-encoder linear map (None = I)
    e_bias: Dict[int, torch.Tensor]                 # j (1..L-1) -> [d_model]
    bg_resid: Dict[int, torch.Tensor]               # j (0..L-1) -> [d_model]
    R_out: LinearOp                                 # final residual-to-readout map (None = I)
    r_out_bias: torch.Tensor                        # [d_model]
    W_out_raw: torch.Tensor                         # [n_out, d_model]
    b_out_raw: torch.Tensor                         # [n_out]
    unsafe_idx: Tuple[int, ...] = (0,)
    safe_idx: Tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        self.n_layers: int = len(self.b_dec)
        if self.n_layers < 2:
            raise ValueError(f"Transcoder graph requires >= 2 layers, got {self.n_layers}.")
        if not self.unsafe_idx or not self.safe_idx:
            raise ValueError("unsafe_idx and safe_idx must be non-empty.")
        overlap = set(self.unsafe_idx) & set(self.safe_idx)
        if overlap:
            raise ValueError(f"unsafe_idx and safe_idx overlap: {overlap}")

        # Infer k_per_layer cleanly from decoders (layer 0) and encoders (layers >= 1)
        if (0, 0) not in self.W_dec:
            raise ValueError("Missing decoder edge (0, 0) in W_dec.")
        k_list = [int(self.W_dec[(0, 0)].shape[1])]
        for j in range(1, self.n_layers):
            k_j = int(self.W_enc[j].shape[0])
            if self.W_enc[j].shape != (k_j, self.d_model):
                raise ValueError(f"W_enc[{j}] shape mismatch: {tuple(self.W_enc[j].shape)}")
            if self.b_enc[j].shape != (k_j,) or self.theta[j].shape != (k_j,):
                raise ValueError(f"b_enc[{j}]/theta[{j}] shape mismatch for k_j={k_j}.")
            k_list.append(k_j)
        self.k_per_layer: Tuple[int, ...] = tuple(k_list)

    @torch.no_grad()
    def forward_unfolded(self, z0: torch.Tensor) -> Dict[str, object]:
        """Exact `d_model`-dimensional PyTorch forward pass (reference ground truth)."""
        z0_64 = z0.to(dtype=torch.float64)
        if z0_64.shape != (self.k_per_layer[0],):
            raise ValueError(f"Expected z0 shape ({self.k_per_layer[0]},), got {tuple(z0_64.shape)}.")

        feats: List[torch.Tensor] = [z0_64]
        pre_acts: Dict[int, torch.Tensor] = {}

        h = self.bg_resid[0].to(torch.float64) + self.b_dec[0].to(torch.float64)
        h = h + F.linear(z0_64, self.W_dec[(0, 0)].to(torch.float64))

        for j in range(1, self.n_layers):
            h_in = _apply_linear_op_vec(self.R_step.get(j - 1), h) + self.bg_resid[j].to(torch.float64)
            x_j = _apply_linear_op_vec(self.E_in.get(j), h_in) + self.e_bias[j].to(torch.float64)
            pre_j = F.linear(x_j, self.W_enc[j].to(torch.float64), self.b_enc[j].to(torch.float64))
            z_j = jump_relu_torch(pre_j, self.theta[j].to(torch.float64))
            pre_acts[j] = pre_j
            feats.append(z_j)

            h = h_in + self.b_dec[j].to(torch.float64)
            for i in range(j + 1):
                if (i, j) in self.W_dec:
                    h = h + F.linear(feats[i], self.W_dec[(i, j)].to(torch.float64))

        h_read = _apply_linear_op_vec(self.R_out, h) + self.r_out_bias.to(torch.float64)
        logits = F.linear(h_read, self.W_out_raw.to(torch.float64), self.b_out_raw.to(torch.float64))
        u_max = logits[list(self.unsafe_idx)].max()
        s_max = logits[list(self.safe_idx)].max()
        margin = u_max - s_max
        return {
            "pre_acts": pre_acts,
            "feats": feats,
            "logits": logits,
            "margin": margin,
        }


@dataclass
class FoldedVirtualGraph:
    """Compact sparse `k_j x k_i` virtual graph with `d_model` completely folded out.

    No field stored for solver lowering has dimension `d_model`:
      - pre_j  = b_fold[j] + sum_{i < j} W_fold[(i, j)] @ z_i
      - z_j    = JumpReLU(pre_j, theta[j])
      - logits = b_out + sum_{i < L} W_out[i] @ z_i
      - margin = max_{u in unsafe_idx} logits[u] - max_{s in safe_idx} logits[s]
    """

    n_layers: int
    k_per_layer: Tuple[int, ...]
    original_d_model: int
    W_fold: Dict[Tuple[int, int], torch.Tensor]     # (i, j) -> [k_j, k_i] float64
    sparse_edges: Dict[Tuple[int, int], SparseEdgeBlock]
    b_fold: Dict[int, torch.Tensor]                 # j (1..L-1) -> [k_j] float64
    theta: Dict[int, torch.Tensor]                  # j (1..L-1) -> [k_j] float64
    W_out: Dict[int, torch.Tensor]                  # i (0..L-1) -> [n_out, k_i] float64
    sparse_out_edges: Dict[int, SparseEdgeBlock]
    b_out: torch.Tensor                             # [n_out] float64
    unsafe_idx: Tuple[int, ...]
    safe_idx: Tuple[int, ...]
    sparsity_tol: float

    @property
    def n_outputs(self) -> int:
        return int(self.b_out.shape[0])

    @property
    def is_single_pair(self) -> bool:
        return len(self.unsafe_idx) == 1 and len(self.safe_idx) == 1

    @property
    def total_edge_entries(self) -> int:
        return sum(blk.shape[0] * blk.shape[1] for blk in self.sparse_edges.values())

    @property
    def total_nonzero_edges(self) -> int:
        return sum(blk.nnz for blk in self.sparse_edges.values())

    @property
    def edge_density(self) -> float:
        tot = self.total_edge_entries
        return (self.total_nonzero_edges / tot) if tot > 0 else 0.0

    def solver_max_matrix_dim(self) -> int:
        """Audits the largest matrix dimension exposed to SMT/MILP (must be <= max(k_j, n_out))."""
        dims = list(self.k_per_layer) + [self.n_outputs]
        for blk in self.sparse_edges.values():
            dims.extend(blk.shape)
        for blk in self.sparse_out_edges.values():
            dims.extend(blk.shape)
        return max(dims)

    def single_pair_margin_readout(self) -> Tuple[Dict[int, torch.Tensor], float]:
        """For single-pair specs, returns exact folded linear margin: d + sum_i c[i]^T z_i."""
        if not self.is_single_pair:
            raise ValueError("single_pair_margin_readout() requires 1 unsafe and 1 safe output.")
        u, s = self.unsafe_idx[0], self.safe_idx[0]
        c_dict = {i: (self.W_out[i][u] - self.W_out[i][s]).clone() for i in range(self.n_layers)}
        d_val = float((self.b_out[u] - self.b_out[s]).item())
        return c_dict, d_val

    @torch.no_grad()
    def forward_torch(self, z0: torch.Tensor) -> Dict[str, object]:
        """Evaluates the folded sparse `k x k` virtual graph in PyTorch float64."""
        z0_64 = z0.to(dtype=torch.float64)
        if z0_64.shape != (self.k_per_layer[0],):
            raise ValueError(f"Expected z0 shape ({self.k_per_layer[0]},), got {tuple(z0_64.shape)}.")

        feats: List[torch.Tensor] = [z0_64]
        pre_acts: Dict[int, torch.Tensor] = {}

        for j in range(1, self.n_layers):
            pre_j = self.b_fold[j].clone()
            for i in range(j):
                blk = self.sparse_edges[(i, j)]
                if blk.nnz > 0:
                    w = self.W_fold[(i, j)]
                    pre_j = pre_j + F.linear(feats[i], w)
            z_j = jump_relu_torch(pre_j, self.theta[j])
            pre_acts[j] = pre_j
            feats.append(z_j)

        logits = self.b_out.clone()
        for i in range(self.n_layers):
            blk = self.sparse_out_edges[i]
            if blk.nnz > 0:
                logits = logits + F.linear(feats[i], self.W_out[i])

        margin = logits[list(self.unsafe_idx)].max() - logits[list(self.safe_idx)].max()
        return {
            "pre_acts": pre_acts,
            "feats": feats,
            "logits": logits,
            "margin": margin,
        }


def _to_sparse_edge_block(
    mat: torch.Tensor,
    src_layer: int,
    dst_layer: int,
    sparsity_tol: float,
) -> Tuple[SparseEdgeBlock, torch.Tensor]:
    """Converts a folded dense matrix to sparse COO storage, dropping entries with |w| <= sparsity_tol."""
    m = mat.to(torch.float64).clone()
    if sparsity_tol > 0.0:
        mask = m.abs() > sparsity_tol
        m = torch.where(mask, m, torch.zeros_like(m))
    else:
        mask = m != 0.0
    nz = torch.nonzero(mask, as_tuple=False)
    rows = tuple(int(x) for x in nz[:, 0].tolist()) if nz.numel() else ()
    cols = tuple(int(x) for x in nz[:, 1].tolist()) if nz.numel() else ()
    vals = tuple(float(m[r, c].item()) for r, c in zip(rows, cols))
    return (
        SparseEdgeBlock(
            src_layer=src_layer,
            dst_layer=dst_layer,
            shape=(int(m.shape[0]), int(m.shape[1])),
            row_indices=rows,
            col_indices=cols,
            values=vals,
        ),
        m,
    )


def fold_transcoder_graph(
    graph: UnfoldedTranscoderGraph,
    sparsity_tol: float = 0.0,
) -> FoldedVirtualGraph:
    """Algebraically folds `W_enc @ E_in @ Phi @ W_dec` into sparse `k_j x k_i` edge blocks.

    Default `sparsity_tol=0.0` is mathematically exact (only exact zeros are omitted from
    the sparse edge lists).
    """
    L = graph.n_layers
    d = graph.d_model

    # Track exact linear residual state propagated from layer 0 to layer j:
    #   h_j_in = h_const_in[j] + sum_{i < j} M_in[(i, j)] @ z_i
    #   h_j    = h_const[j]    + sum_{i <= j} M[(i, j)] @ z_i
    h_const: Dict[int, torch.Tensor] = {
        0: graph.bg_resid[0].to(torch.float64) + graph.b_dec[0].to(torch.float64)
    }
    M_post: Dict[Tuple[int, int], torch.Tensor] = {
        (0, 0): graph.W_dec[(0, 0)].to(torch.float64).clone()
    }

    W_fold: Dict[Tuple[int, int], torch.Tensor] = {}
    sparse_edges: Dict[Tuple[int, int], SparseEdgeBlock] = {}
    b_fold: Dict[int, torch.Tensor] = {}
    theta: Dict[int, torch.Tensor] = {}

    for j in range(1, L):
        r_prev = graph.R_step.get(j - 1)
        h_const_in = _apply_linear_op_vec(r_prev, h_const[j - 1]) + graph.bg_resid[j].to(torch.float64)

        e_op = graph.E_in.get(j)
        w_enc_j = graph.W_enc[j].to(torch.float64)
        # Fold left operator W_enc[j] @ E_in[j] ONCE per destination layer j
        w_enc_eff = _apply_left_linear_op(w_enc_j, e_op)  # [k_j, d_model]

        x_const = _apply_linear_op_vec(e_op, h_const_in) + graph.e_bias[j].to(torch.float64)
        b_fold[j] = F.linear(x_const, w_enc_j, graph.b_enc[j].to(torch.float64))
        theta[j] = graph.theta[j].to(torch.float64).clone()

        for i in range(j):
            m_in_ij = _apply_linear_op_mat(r_prev, M_post[(i, j - 1)])  # [d_model, k_i]
            # EXACT FOLD: [k_j, d_model] @ [d_model, k_i] -> [k_j, k_i] (k x k when uniform k!)
            w_ij_dense = w_enc_eff @ m_in_ij
            blk, w_ij_clean = _to_sparse_edge_block(w_ij_dense, i, j, sparsity_tol)
            sparse_edges[(i, j)] = blk
            W_fold[(i, j)] = w_ij_clean

            # Carry forward into h_j, adding cross-layer decoder W_dec[(i, j)] if present
            if (i, j) in graph.W_dec:
                M_post[(i, j)] = m_in_ij + graph.W_dec[(i, j)].to(torch.float64)
            else:
                M_post[(i, j)] = m_in_ij

        # Self decoder contribution at layer j: W_dec[(j, j)] (zero matrix if omitted)
        if (j, j) in graph.W_dec:
            M_post[(j, j)] = graph.W_dec[(j, j)].to(torch.float64).clone()
        else:
            M_post[(j, j)] = torch.zeros(d, graph.k_per_layer[j], dtype=torch.float64)

        h_const[j] = h_const_in + graph.b_dec[j].to(torch.float64)

    # Fold final readout head: W_out_raw @ R_out @ M_post[(i, L-1)] -> [n_out, k_i]
    w_out_eff = _apply_left_linear_op(graph.W_out_raw.to(torch.float64), graph.R_out)
    h_read_const = _apply_linear_op_vec(graph.R_out, h_const[L - 1]) + graph.r_out_bias.to(torch.float64)
    b_out = F.linear(h_read_const, graph.W_out_raw.to(torch.float64), graph.b_out_raw.to(torch.float64))

    W_out: Dict[int, torch.Tensor] = {}
    sparse_out_edges: Dict[int, SparseEdgeBlock] = {}
    for i in range(L):
        wo_dense = w_out_eff @ M_post[(i, L - 1)]
        blk, wo_clean = _to_sparse_edge_block(wo_dense, i, L, sparsity_tol)
        sparse_out_edges[i] = blk
        W_out[i] = wo_clean

    return FoldedVirtualGraph(
        n_layers=L,
        k_per_layer=graph.k_per_layer,
        original_d_model=d,
        W_fold=W_fold,
        sparse_edges=sparse_edges,
        b_fold=b_fold,
        theta=theta,
        W_out=W_out,
        sparse_out_edges=sparse_out_edges,
        b_out=b_out,
        unsafe_idx=graph.unsafe_idx,
        safe_idx=graph.safe_idx,
        sparsity_tol=sparsity_tol,
    )
