"""Periodic neighbor geometry for atom encoders and independent field queries.

Cells contain lattice vectors in their rows. Neighbor selection is performed on
detached CPU coordinates; reconstructing the selected edges with ``edge_vectors``
preserves gradients with respect to positions, query coordinates, and the cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor


@dataclass(frozen=True)
class AtomicStructure:
    """An atomic structure in Cartesian coordinates, conventionally angstroms."""

    numbers: Tensor
    positions: Tensor
    cell: Tensor
    pbc: Tensor

    def __post_init__(self) -> None:
        self.validate()

    @property
    def num_atoms(self) -> int:
        return self.numbers.shape[0]

    def validate(self) -> None:
        if not all(isinstance(t, Tensor) for t in
                   (self.numbers, self.positions, self.cell, self.pbc)):
            raise TypeError("Structure fields must be torch tensors.")
        if self.numbers.ndim != 1 or self.numbers.dtype != torch.long:
            raise ValueError("numbers must have shape [N] and dtype torch.long.")
        if self.positions.shape != (self.num_atoms, 3):
            raise ValueError("positions must have shape [N, 3].")
        if self.cell.shape != (3, 3):
            raise ValueError("cell must have shape [3, 3], with lattice vectors in rows.")
        if self.pbc.shape != (3,) or self.pbc.dtype != torch.bool:
            raise ValueError("pbc must have shape [3] and dtype torch.bool.")
        if not self.positions.is_floating_point():
            raise ValueError("positions must have a floating point dtype.")
        if self.cell.dtype != self.positions.dtype:
            raise ValueError("cell and positions must have the same floating point dtype.")
        if any(t.device != self.positions.device for t in
               (self.numbers, self.cell, self.pbc)):
            raise ValueError("All structure tensors must be on the same device.")
        if not bool(torch.isfinite(self.positions).all()) or not bool(torch.isfinite(self.cell).all()):
            raise ValueError("positions and cell must be finite.")
        if self.num_atoms and not bool(((self.numbers >= 1) & (self.numbers <= 118)).all()):
            raise ValueError("Atomic numbers must be between 1 and 118.")
        sign, logdet = torch.linalg.slogdet(self.cell.detach().to(device="cpu", dtype=torch.float64))
        if sign.item() == 0 or not bool(torch.isfinite(logdet)):
            raise ValueError("cell must be nonsingular, including for nonperiodic structures.")

    def to(self, device=None, dtype=None) -> AtomicStructure:
        """Move the structure without converting integer or boolean metadata."""
        positions = self.positions.to(device=device, dtype=dtype)
        return AtomicStructure(
            self.numbers.to(device=positions.device),
            positions,
            self.cell.to(device=positions.device, dtype=positions.dtype),
            self.pbc.to(device=positions.device),
        )


@dataclass(frozen=True)
class EdgeIndex:
    """Directed atom-to-target edges and integer source lattice-image shifts."""

    source: Tensor
    target: Tensor
    shifts: Tensor

    def __post_init__(self) -> None:
        if not all(isinstance(t, Tensor) for t in (self.source, self.target, self.shifts)):
            raise TypeError("Edge fields must be torch tensors.")
        if self.source.ndim != 1 or self.target.shape != self.source.shape:
            raise ValueError("source and target must have matching shape [E].")
        if self.shifts.shape != (self.source.numel(), 3):
            raise ValueError("shifts must have shape [E, 3].")
        if any(t.dtype != torch.long for t in (self.source, self.target, self.shifts)):
            raise ValueError("All edge tensors must have dtype torch.long.")
        if any(t.device != self.source.device for t in (self.target, self.shifts)):
            raise ValueError("All edge tensors must be on the same device.")

    @property
    def num_edges(self) -> int:
        return self.source.numel()

    def to(self, device=None) -> EdgeIndex:
        return EdgeIndex(self.source.to(device=device), self.target.to(device=device),
                         self.shifts.to(device=device))


def _empty_edges(device: torch.device) -> EdgeIndex:
    return EdgeIndex(torch.empty(0, dtype=torch.long, device=device),
                     torch.empty(0, dtype=torch.long, device=device),
                     torch.empty((0, 3), dtype=torch.long, device=device))


def _validate_targets(structure: AtomicStructure, targets: Tensor) -> None:
    if not isinstance(targets, Tensor) or targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("Target positions must be a tensor of shape [M, 3].")
    if targets.dtype != structure.positions.dtype or targets.device != structure.positions.device:
        raise ValueError("Target positions must match the structure's dtype and device.")
    if not bool(torch.isfinite(targets).all()):
        raise ValueError("Target positions must be finite.")


def _build_graph(structure: AtomicStructure, targets: Tensor, cutoff: float,
                 exclude_self: bool) -> EdgeIndex:
    _validate_targets(structure, targets)
    cutoff = float(cutoff)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and strictly positive.")
    device = structure.positions.device
    if structure.num_atoms == 0 or targets.shape[0] == 0:
        return _empty_edges(device)

    cell = structure.cell.detach().to(device="cpu", dtype=torch.float64).numpy()
    atoms = structure.positions.detach().to(device="cpu", dtype=torch.float64).numpy()
    queries = targets.detach().to(device="cpu", dtype=torch.float64).numpy()
    periodic = structure.pbc.detach().cpu().numpy()
    inverse = np.linalg.inv(cell)
    atom_fractional, query_fractional = atoms @ inverse, queries @ inverse

    # Search in a canonical periodic cell, but keep the wrapping offsets so the
    # returned shifts refer to the caller's original, potentially unwrapped data.
    atom_wrap = np.zeros_like(atom_fractional, dtype=np.int64)
    query_wrap = np.zeros_like(query_fractional, dtype=np.int64)
    atom_wrap[:, periodic] = np.floor(atom_fractional[:, periodic]).astype(np.int64)
    query_wrap[:, periodic] = np.floor(query_fractional[:, periodic]).astype(np.int64)
    canonical_atoms = atoms - atom_wrap @ cell
    canonical_queries = queries - query_wrap @ cell
    atom_fractional = canonical_atoms @ inverse
    query_fractional = canonical_queries @ inverse

    # |d_cart| <= cutoff implies |d_frac[k]| <= cutoff * |inv(cell)[:, k]|.
    # This reciprocal-cell bound covers skew cells and every periodic image,
    # even when multiple images of one atom lie inside the cutoff sphere.
    fractional_radius = cutoff * np.linalg.norm(inverse, axis=0)
    ranges = []
    for axis in range(3):
        if periodic[axis]:
            lower = query_fractional[:, axis].min() - atom_fractional[:, axis].max() - fractional_radius[axis]
            upper = query_fractional[:, axis].max() - atom_fractional[:, axis].min() + fractional_radius[axis]
            # One extra image at each boundary protects enumeration against
            # floating point roundoff; the KD tree applies the actual radius.
            ranges.append(range(math.floor(lower), math.ceil(upper) + 1))
        else:
            ranges.append(range(1))
    image_shifts = np.asarray(list(product(*ranges)), dtype=np.int64)
    image_positions = (canonical_atoms[None, :, :] +
                       (image_shifts @ cell)[:, None, :]).reshape(-1, 3)
    tree = cKDTree(image_positions)
    neighbors = tree.query_ball_point(canonical_queries, r=cutoff, return_sorted=True)
    counts = np.fromiter((len(n) for n in neighbors), dtype=np.int64, count=len(neighbors))
    if not counts.sum():
        return _empty_edges(device)
    image_indices = np.concatenate(neighbors).astype(np.int64)
    source = image_indices % structure.num_atoms
    target = np.repeat(np.arange(len(queries), dtype=np.int64), counts)
    shifts = image_shifts[image_indices // structure.num_atoms] - atom_wrap[source] + query_wrap[target]
    if exclude_self:
        keep = ~((source == target) & np.all(shifts == 0, axis=1))
        source, target, shifts = source[keep], target[keep], shifts[keep]

    # Stable target/source/image ordering makes graph construction reproducible.
    order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], source, target))
    return EdgeIndex(torch.as_tensor(source[order], dtype=torch.long, device=device),
                     torch.as_tensor(target[order], dtype=torch.long, device=device),
                     torch.as_tensor(shifts[order], dtype=torch.long, device=device))


def build_atom_graph(structure: AtomicStructure, cutoff: float) -> EdgeIndex:
    """Include all atom images at distance <= cutoff, except each zero-image self.

    Distinct atoms at identical positions and nonzero periodic self images remain
    valid edges. There is no neighbor cap or minimum-image approximation.
    """
    return _build_graph(structure, structure.positions, cutoff, exclude_self=True)


def build_query_graph(structure: AtomicStructure, queries: Tensor, cutoff: float) -> EdgeIndex:
    """Build independent atom-to-query neighborhoods without query-query edges.

    A query may coincide with an atom. All source images at distance <= cutoff
    are included. KD-tree searches avoid a dense query-by-atom distance matrix.
    """
    return _build_graph(structure, queries, cutoff, exclude_self=False)


def edge_vectors(structure: AtomicStructure, target_positions: Tensor, edges: EdgeIndex) -> Tensor:
    """Reconstruct differentiable source-image minus target displacement vectors."""
    _validate_targets(structure, target_positions)
    if edges.source.device != structure.positions.device:
        raise ValueError("Edges and structure must be on the same device.")
    return (structure.positions[edges.source]
            + edges.shifts.to(dtype=structure.cell.dtype) @ structure.cell
            - target_positions[edges.target])
