"""Spin-averaged ELF, with spin channels defined by reversing site moments.

One atom-to-field network f(x; Z, R, m) receives each site's signed collinear
moment m (muB, positive means spin-up majority) as an extra scalar input:

    spin-up   = sigmoid(f(x;  m))
    spin-down = sigmoid(f(x; -m))
    default   = (spin-up + spin-down) / 2

Reversing every moment swaps the two channels exactly, a structure without
moments has identical channels, and sites with m = 0 cannot create a spin
difference. A separate geometry-only network predicts site moments for users
who do not supply them; its global sign is arbitrary and is oriented so the
predicted total moment is nonnegative.

Structures are batched as disjoint graphs. Edge offsets carry each source
atom's lattice image in Cartesian coordinates, so cells may differ per structure.
The reversed-moment evaluation runs only for structures with a nonzero moment.

Optional far field: the decoder only sees atoms within the query cutoff, so a grid
point in vacuum receives no input and gets one constant value. With
``far_field=True`` every query also receives, per length scale lambda,
logsumexp_k(a_k - d_k / lambda) over its 16 nearest atom images (d_k distance,
a_k learned from that atom's encoded scalars), plus log(1 + d_nearest). This
smooth, rotation-invariant summary enters the readout through a zero-initialized
layer, switched on smoothly between 3 and 5 A from the nearest atom, so points
near atoms are unchanged and a new model starts identical to one without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn

from .geometry import AtomicStructure, build_atom_graph, build_query_graph
from .model import WISP, AtomicInteraction, ModelConfig, field_irreps

MAX_MOMENT_MUB = 8.0  # bound for predicted site moments fed back into the field network
FAR_NEIGHBORS = 16
FAR_SCALES = (1.0, 2.0, 4.0)  # angstrom
FAR_SWITCH = (3.0, 5.0)  # far term off below, fully on above (angstrom from the nearest atom)


@dataclass
class _Edges:
    source: Tensor
    target: Tensor


@dataclass
class GraphBatch:
    numbers: Tensor        # [N] atomic numbers
    positions: Tensor      # [N, 3] Cartesian, angstrom
    moments: Tensor        # [N] signed site moments, muB
    atom_batch: Tensor     # [N] structure index of each atom
    atom_source: Tensor    # [E]
    atom_target: Tensor    # [E]
    atom_offsets: Tensor   # [E, 3] Cartesian lattice image of each source atom
    queries: Tensor        # [M, 3]
    query_batch: Tensor    # [M] structure index of each query
    query_source: Tensor   # [F] atom index
    query_target: Tensor   # [F] query index
    query_offsets: Tensor  # [F, 3]
    far_index: Tensor      # [M, K] nearest atom images (atom index), nearest first
    far_distance: Tensor   # [M, K] their distances, angstrom
    num_structures: int

    def _map(self, action) -> GraphBatch:
        return GraphBatch(**{item.name: action(getattr(self, item.name))
                             if isinstance(getattr(self, item.name), Tensor) else getattr(self, item.name)
                             for item in fields(self)})

    def to(self, device, non_blocking: bool = False) -> GraphBatch:
        return self._map(lambda value: value.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> GraphBatch:
        return self._map(lambda value: value.pin_memory())


def reduced_cell(cell) -> np.ndarray:
    """A short, nearly orthogonal basis of the same lattice (pairwise size reduction).

    Periodic images depend only on the lattice, not on its basis; a reduced basis
    keeps the image enumeration below small even for very skewed cells.
    """
    basis = np.array(cell, dtype=np.float64)
    for _ in range(1000):
        changed = False
        basis = basis[np.argsort(np.linalg.norm(basis, axis=1))]
        for i in range(3):
            for j in range(3):
                if i != j:
                    ratio = basis[i] @ basis[j] / (basis[j] @ basis[j])
                    if abs(ratio) > 0.5 + 1e-9:
                        basis[i] -= np.rint(ratio) * basis[j]
                        changed = True
        if not changed:
            return basis
    raise RuntimeError("cell reduction did not converge")


def nearest_atoms(positions, cell, queries, count: int = FAR_NEIGHBORS) -> tuple[np.ndarray, np.ndarray]:
    """Exact distances and atom indices of the ``count`` nearest periodic atom images.

    Images of the 27 neighboring cells give an upper bound R on every query's
    count-th distance; then all images that can lie within R are enumerated with
    the reciprocal-cell bound used for neighbor lists, which also covers skewed cells.
    """
    positions = np.asarray(positions, dtype=np.float64)
    cell, queries = reduced_cell(cell), np.asarray(queries, dtype=np.float64)

    def search(ranges):
        shifts = np.asarray(list(product(*ranges)), dtype=np.float64) @ cell
        images = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        distance, index = cKDTree(images).query(queries, k=count)
        return distance.reshape(-1, count), (index % len(positions)).reshape(-1, count)

    distance, _ = search([range(-1, 2)] * 3)
    radius = float(distance[:, -1].max())
    inverse = np.linalg.inv(cell)
    atom_fraction, query_fraction = positions @ inverse, queries @ inverse
    reach = radius * np.linalg.norm(inverse, axis=0)
    ranges = [range(math.floor(query_fraction[:, a].min() - atom_fraction[:, a].max() - reach[a]),
                    math.ceil(query_fraction[:, a].max() - atom_fraction[:, a].min() + reach[a]) + 1)
              for a in range(3)]
    distance, index = search(ranges)
    return distance.astype(np.float32), index


def graph_sample(numbers, positions, cell, queries, moments, config: ModelConfig) -> dict:
    """Neighbor lists for one periodic structure, as NumPy arrays for batching."""
    cell = np.asarray(cell, dtype=np.float64)
    structure = AtomicStructure(torch.as_tensor(np.asarray(numbers), dtype=torch.long),
                                torch.as_tensor(np.asarray(positions, dtype=np.float64)),
                                torch.as_tensor(cell), torch.ones(3, dtype=torch.bool))
    query_tensor = torch.as_tensor(np.asarray(queries, dtype=np.float64))
    atom = build_atom_graph(structure, config.atom_cutoff)
    query = build_query_graph(structure, query_tensor, config.query_cutoff)
    moments = np.asarray(moments, dtype=np.float32)
    if moments.shape != (len(numbers),) or not np.isfinite(moments).all():
        raise ValueError("moments must be finite with one value per atom")
    return {
        "numbers": structure.numbers.numpy(),
        "positions": np.asarray(positions, dtype=np.float32),
        "moments": moments,
        "atom_source": atom.source.numpy(), "atom_target": atom.target.numpy(),
        "atom_offsets": (atom.shifts.numpy() @ cell).astype(np.float32),
        "queries": np.asarray(queries, dtype=np.float32),
        "query_source": query.source.numpy(), "query_target": query.target.numpy(),
        "query_offsets": (query.shifts.numpy() @ cell).astype(np.float32),
        **dict(zip(("far_distance", "far_index"), nearest_atoms(positions, cell, queries))),
    }


def collate_graphs(samples: list[dict]) -> GraphBatch:
    parts = {name: [] for name in ("numbers", "positions", "moments", "atom_batch", "atom_source",
                                   "atom_target", "atom_offsets", "queries", "query_batch",
                                   "query_source", "query_target", "query_offsets",
                                   "far_index", "far_distance")}
    atoms = queries = 0
    for index, sample in enumerate(samples):
        n, m = len(sample["numbers"]), len(sample["queries"])
        for name in ("numbers", "positions", "moments", "atom_offsets", "queries", "query_offsets",
                     "far_distance"):
            parts[name].append(sample[name])
        parts["far_index"].append(sample["far_index"] + atoms)
        parts["atom_source"].append(sample["atom_source"] + atoms)
        parts["atom_target"].append(sample["atom_target"] + atoms)
        parts["query_source"].append(sample["query_source"] + atoms)
        parts["query_target"].append(sample["query_target"] + queries)
        parts["atom_batch"].append(np.full(n, index, dtype=np.int64))
        parts["query_batch"].append(np.full(m, index, dtype=np.int64))
        atoms, queries = atoms + n, queries + m
    tensors = {name: torch.from_numpy(np.concatenate(values)) for name, values in parts.items()}
    return GraphBatch(**tensors, num_structures=len(samples))


def pieces(batch: GraphBatch, max_edges: int):
    """Split a batch into contiguous query ranges with at most max_edges query edges each.

    Query edges are sorted by query (per-sample graphs are target-ordered and
    concatenated in order), so each range owns a contiguous slice of edges. Dense
    cells need far more edges per grid point; this bounds GPU memory regardless.
    """
    m = batch.queries.shape[0]
    cumulative = torch.cumsum(torch.bincount(batch.query_target, minlength=m), 0)
    start = 0
    while start < m:
        before = int(cumulative[start - 1]) if start else 0
        stop = int(torch.searchsorted(cumulative, before + max_edges, right=True))
        stop = min(max(stop, start + 1), m)
        first, last = before, int(cumulative[stop - 1])
        yield start, stop, GraphBatch(
            numbers=batch.numbers, positions=batch.positions, moments=batch.moments,
            atom_batch=batch.atom_batch, atom_source=batch.atom_source,
            atom_target=batch.atom_target, atom_offsets=batch.atom_offsets,
            queries=batch.queries[start:stop], query_batch=batch.query_batch[start:stop],
            query_source=batch.query_source[first:last],
            query_target=batch.query_target[first:last] - start,
            query_offsets=batch.query_offsets[first:last], far_index=batch.far_index[start:stop],
            far_distance=batch.far_distance[start:stop], num_structures=batch.num_structures)
        start = stop


class MomentNetwork(nn.Module):
    """Geometry-only per-site moments; the global sign is not identifiable."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.channels = config.channels
        self.irreps = field_irreps(config.channels, config.lmax)
        self.embedding = nn.Embedding(config.max_atomic_number + 1, config.channels, padding_idx=0)
        self.interactions = nn.ModuleList([
            AtomicInteraction(self.irreps, config) for _ in range(config.num_interactions)
        ])
        self.readout = nn.Sequential(nn.Linear(config.channels, config.radial_hidden), nn.SiLU(),
                                     nn.Linear(config.radial_hidden, 1))

    def forward(self, numbers: Tensor, vectors: Tensor, edges: _Edges) -> Tensor:
        scalars = self.embedding(numbers)
        features = torch.cat((scalars, scalars.new_zeros((len(scalars), self.irreps.dim - self.channels))), -1)
        for interaction in self.interactions:
            features = interaction(features, vectors, edges)
        return self.readout(features[:, :self.channels]).squeeze(-1)


class SpinWISP(nn.Module):
    """``moment_conditioning=False`` is the geometry-only baseline: no moment input and
    two independent readout outputs (spin-up, spin-down).

    ``enforce_spin_exchange=False`` retains moment inputs but uses an ordinary
    two-output readout, without tying the outputs under reversal.
    """

    def __init__(self, config: ModelConfig | None = None, far_field: bool = False,
                 moment_conditioning: bool = True, enforce_spin_exchange: bool = True):
        super().__init__()
        self.config = config or ModelConfig()
        if self.config.encoder != "atom":
            raise ValueError("SpinWISP requires the atom-context encoder")
        channels = self.config.channels
        self.field = WISP(self.config)
        self.moment_conditioning = moment_conditioning
        self.enforce_spin_exchange = moment_conditioning and enforce_spin_exchange
        if moment_conditioning:
            self.moment_input = nn.Sequential(nn.Linear(1, channels), nn.SiLU(), nn.Linear(channels, channels))
        else:
            self.field.readout[-1] = nn.Linear(self.field.readout[-1].in_features, 2)
        self.moment_model = MomentNetwork(self.config)
        self.far_field = far_field
        if far_field:
            self.far_atom = nn.Linear(channels, len(FAR_SCALES))
            self.far_readout = nn.Sequential(
                nn.Linear(len(FAR_SCALES) + 1, self.config.radial_hidden), nn.SiLU(),
                nn.Linear(self.config.radial_hidden, channels * (self.config.lmax + 2)))
            nn.init.zeros_(self.far_readout[-1].weight)
            nn.init.zeros_(self.far_readout[-1].bias)
            self.register_buffer("far_scales", torch.tensor(FAR_SCALES))
        if moment_conditioning and not self.enforce_spin_exchange:
            # Replace this last so all shared modules retain their original initialization.
            self.field.readout[-1] = nn.Linear(self.field.readout[-1].in_features, 2)

    def _far_term(self, features: Tensor, far_index: Tensor, far_distance: Tensor) -> Tensor:
        """Readout correction from the nearest atom images; zero within 3 A of an atom."""
        logits = self.far_atom(features[:, :self.config.channels])            # [atoms, scales]
        terms = logits[far_index] - far_distance[..., None] / self.far_scales  # [queries, K, scales]
        nearest = far_distance[:, :1]
        inputs = torch.cat((torch.logsumexp(terms, dim=1), torch.log1p(nearest)), dim=-1)
        t = ((nearest - FAR_SWITCH[0]) / (FAR_SWITCH[1] - FAR_SWITCH[0])).clamp(0, 1)
        return self.far_readout(inputs) * (t ** 3 * (10 - 15 * t + 6 * t ** 2))

    @staticmethod
    def _atom_vectors(batch: GraphBatch) -> Tensor:
        return (batch.positions[batch.atom_source] + batch.atom_offsets
                - batch.positions[batch.atom_target])

    def channel_logits(self, batch: GraphBatch, moments: Tensor) -> Tensor:
        """Return [M, 2] up/down logits, optionally enforcing spin-channel exchange.

        The reversed copy runs only for structures with a nonzero moment, as extra
        disjoint graph nodes in the same pass. For the others reversing changes no
        input, so spin-down equals spin-up exactly and is copied.
        """
        n, m, field = batch.positions.shape[0], batch.queries.shape[0], self.field
        channels = self.config.channels
        magnetic = torch.zeros(batch.num_structures, dtype=torch.bool, device=moments.device)
        if self.enforce_spin_exchange:
            magnetic[batch.atom_batch[moments != 0]] = True
        atom_copy, query_copy = magnetic[batch.atom_batch], magnetic[batch.query_batch]
        atom_index = torch.full((n,), -1, dtype=torch.long, device=moments.device)
        atom_index[atom_copy] = n + torch.arange(int(atom_copy.sum()), device=moments.device)
        query_index = torch.full((m,), -1, dtype=torch.long, device=moments.device)
        query_index[query_copy] = m + torch.arange(int(query_copy.sum()), device=moments.device)
        atom_edge = atom_copy[batch.atom_target]
        query_edge = query_copy[batch.query_target]
        atom_edges = _Edges(torch.cat((batch.atom_source, atom_index[batch.atom_source[atom_edge]])),
                            torch.cat((batch.atom_target, atom_index[batch.atom_target[atom_edge]])))
        query_edges = _Edges(torch.cat((batch.query_source, atom_index[batch.query_source[query_edge]])),
                             torch.cat((batch.query_target, query_index[batch.query_target[query_edge]])))
        atom_vectors = self._atom_vectors(batch)
        atom_vectors = torch.cat((atom_vectors, atom_vectors[atom_edge]))
        query_vectors = (batch.positions[batch.query_source] + batch.query_offsets
                         - batch.queries[batch.query_target])
        query_vectors = torch.cat((query_vectors, query_vectors[query_edge]))
        signed = torch.cat((moments, -moments[atom_copy]))[:, None]
        numbers = torch.cat((batch.numbers, batch.numbers[atom_copy]))
        scalars = field.embedding(numbers)
        if self.moment_conditioning:
            scalars = scalars + self.moment_input(signed)
        features = torch.cat((scalars, scalars.new_zeros((len(scalars), field.irreps.dim - channels))), -1)
        for interaction in field.interactions:
            features = interaction(features, atom_vectors, atom_edges)
        values = field.query_message(features, query_vectors, query_edges, m + int(query_copy.sum()))
        values = field.query_gate(field.query_correlations(values))
        invariants = [values[:, :channels]]
        for (mul, ir), block in zip(field.irreps, field.irreps.slices()):
            invariants.append(values[:, block].reshape(-1, mul, ir.dim).square().mean(-1))
        readout = torch.cat(invariants, dim=-1)
        if self.far_field:
            far_index = torch.cat((batch.far_index, atom_index[batch.far_index[query_copy]]))
            far_distance = torch.cat((batch.far_distance, batch.far_distance[query_copy]))
            readout = readout + self._far_term(features, far_index, far_distance)
        if not self.enforce_spin_exchange:
            return field.readout(readout)
        logits = field.readout(readout).squeeze(-1)
        up = logits[:m]
        return torch.stack((up, up.masked_scatter(query_copy, logits[m:])), dim=-1)

    def predicted_moments(self, batch: GraphBatch) -> Tensor:
        """Raw per-site moments; the sign of each structure is arbitrary."""
        return self.moment_model(batch.numbers, self._atom_vectors(batch),
                                 _Edges(batch.atom_source, batch.atom_target))

    @staticmethod
    def orient(moments: Tensor, batch: GraphBatch) -> Tensor:
        """Prepare predicted moments as field-network input.

        Clamp to the physical range (published MatPES site moments never exceed
        7.23 muB; an unphysical 0.9 A atom pair once drew 306 muB, which overflowed
        the field network), then choose each structure's sign so its total moment
        is nonnegative.
        """
        moments = moments.clamp(-MAX_MOMENT_MUB, MAX_MOMENT_MUB)
        totals = moments.new_zeros(batch.num_structures).index_add(0, batch.atom_batch, moments)
        return moments * torch.where(totals < 0, -1.0, 1.0).to(moments)[batch.atom_batch]

    def forward(self, batch: GraphBatch, moments: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Up/down ELF [M, 2] for the given moments (default: batch.moments) and predicted moments."""
        used = batch.moments if moments is None else moments
        return torch.sigmoid(self.channel_logits(batch, used)), self.predicted_moments(batch)


def build_spin_model(config: ModelConfig, training_settings: dict) -> SpinWISP:
    """The SpinWISP variant recorded in a spin training configuration (dict)."""
    return SpinWISP(config, far_field=bool(training_settings.get("far_field", False)),
                    moment_conditioning=bool(training_settings.get("moment_conditioning", True)),
                    enforce_spin_exchange=bool(training_settings.get("enforce_spin_exchange", True)))


@torch.inference_mode()
def predict_spin_grid(model: SpinWISP, structure: AtomicStructure, queries: Tensor,
                      moments: Tensor | None = None, chunk_size: int = 4096,
                      max_edges: int = 20_000, progress=None) -> tuple[Tensor, Tensor]:
    """Return up/down ELF [M, 2] on CPU and the site moments used.

    Without supplied moments the oriented prediction of the moment network is used.
    Neighbor lists are built for ``chunk_size`` points at a time, and each network
    pass covers at most ``max_edges`` atom-to-point pairs (before the reversed-moment
    copy), which bounds memory in dense cells. ``progress(done, total)`` is called
    after every chunk.
    """
    parameter = next(model.parameters())
    numbers = structure.numbers.cpu().numpy()
    positions = structure.positions.detach().cpu().double().numpy()
    cell = structure.cell.detach().cpu().double().numpy()
    points = queries.detach().cpu().double().numpy()
    if moments is not None and not model.moment_conditioning:
        raise ValueError("this geometry-only checkpoint has no moment input")
    if moments is not None:
        moments = torch.as_tensor(moments, dtype=torch.float32).reshape(-1)
        if moments.shape != (len(numbers),) or not bool(torch.isfinite(moments).all()):
            raise ValueError("moments must be finite with one value per atom")
    placeholder = np.zeros(len(numbers), dtype=np.float32)
    first = collate_graphs([graph_sample(numbers, positions, cell, points[:1], placeholder,
                                         model.config)]).to(parameter.device)
    if moments is None:
        moments = SpinWISP.orient(model.predicted_moments(first), first)
    moments = moments.to(parameter.device, dtype=parameter.dtype)
    outputs = []
    for start in range(0, len(points), chunk_size):
        sample = graph_sample(numbers, positions, cell, points[start:start + chunk_size], placeholder,
                              model.config)
        for _, _, batch in pieces(collate_graphs([sample]).to(parameter.device), max_edges):
            values = torch.sigmoid(model.channel_logits(batch, moments))
            if not bool(torch.isfinite(values).all()):
                raise FloatingPointError("model produced nonfinite ELF values")
            outputs.append(values.cpu())
        if progress is not None:
            progress(min(start + chunk_size, len(points)), len(points))
    return torch.cat(outputs), moments.cpu()
