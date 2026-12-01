"""Layers of the E(3)-equivariant atom-to-field network.

The atomic encoder uses learned channelwise tensor correlations inspired by
ACE/MACE; it is not the MACE symmetric-contraction architecture. Query points
receive atomic messages and have their own tensor correlations before the
even-scalar readout. ``spin_model.SpinWISP`` assembles these layers into the
moment-conditioned model and runs them.
"""

from __future__ import annotations

import math
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .geometry import EdgeIndex


@contextmanager
def quiet_torchscript():
    """Hide the TorchScript deprecation notices that recent PyTorch prints for e3nn.

    e3nn compiles its tensor products and spherical harmonics with TorchScript,
    at import and again in every forward pass.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*TorchScript.*", category=UserWarning)
        yield


with quiet_torchscript():
    from e3nn import o3


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 32
    lmax: int = 2
    num_interactions: int = 2
    correlation: int = 3
    query_correlation: int = 2
    atom_cutoff: float = 5.0
    query_cutoff: float = 5.0
    num_radial: int = 8
    radial_hidden: int = 64
    avg_num_neighbors: float = 16.0
    origin_scale: float = 0.1
    max_atomic_number: int = 118
    # The two fields below select nothing. They are stored in existing checkpoints
    # and are kept so that those checkpoints and their configurations still load.
    encoder: str = "atom"
    probe_scales: tuple[float, ...] = (0.5, 1.0)

    def __post_init__(self) -> None:
        if self.encoder != "atom":
            raise ValueError("encoder must be atom")
        if not isinstance(self.probe_scales, (tuple, list)) or not self.probe_scales:
            raise ValueError("probe_scales must be a nonempty tuple/list of cutoff fractions")
        if any(type(s) not in (int, float) or not math.isfinite(s) or not 0 < s <= 1
               for s in self.probe_scales):
            raise ValueError("probe_scales must contain finite numbers in (0, 1]")
        scales = tuple(float(s) for s in self.probe_scales)
        if tuple(sorted(set(scales))) != scales or scales[-1] != 1.0:
            raise ValueError("probe_scales must increase strictly and end at 1.0")
        # Normalize TOML lists so checkpoint/config equality stays meaningful.
        object.__setattr__(self, "probe_scales", scales)
        for name in (
            "channels", "num_interactions", "num_radial", "radial_hidden", "max_atomic_number"
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.lmax) is not int or not 0 <= self.lmax <= 4:
            raise ValueError("lmax must be an integer between 0 and 4")
        for name in ("correlation", "query_correlation"):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 3:
                raise ValueError(f"{name} must be an integer between 1 and 3")
        for name in ("atom_cutoff", "query_cutoff", "avg_num_neighbors", "origin_scale"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def as_dict(self) -> dict:
        return asdict(self)


def field_irreps(channels: int, lmax: int) -> o3.Irreps:
    """Natural parity tensors: scalars, polar vectors, even rank-two tensors..."""
    return o3.Irreps([(channels, (ell, (-1) ** ell)) for ell in range(lmax + 1)])


class RadialBasis(nn.Module):
    """Smooth radial features and a C2 cutoff envelope.

    Gaussian features use a smooth radius so they are differentiable even at
    a query that coincides with an atom. Centers remain approximately uniform
    in physical distance outside the small origin regularization region.
    """

    def __init__(self, count: int, cutoff: float, origin_scale: float):
        super().__init__()
        self.cutoff = cutoff
        self.origin_scale = origin_scale
        self.register_buffer("centers", torch.linspace(0.0, 1.0, count))
        self.width = float(max(count - 1, 1))

    def forward(self, vectors: Tensor) -> tuple[Tensor, Tensor]:
        squared = (vectors / self.cutoff).square().sum(-1)
        # sqrt is used only in the C2 envelope; clamp avoids an infinite
        # sqrt derivative at zero, where the envelope derivatives vanish.
        radius = squared.clamp_min(1.0e-16).sqrt().clamp(max=1.0)
        envelope = (1 - 10 * radius**3 + 15 * radius**4 - 6 * radius**5).clamp_min(0)
        envelope = torch.where(squared < 1.0, envelope, torch.zeros_like(envelope))
        smoothing = self.origin_scale / self.cutoff
        smooth_radius = (torch.sqrt(squared + smoothing**2) - smoothing)
        smooth_radius = smooth_radius / (math.sqrt(1 + smoothing**2) - smoothing)
        basis = torch.exp(-((smooth_radius[:, None] - self.centers) * self.width) ** 2)
        return basis, envelope


class TensorMessage(nn.Module):
    """Radially weighted channelwise tensor convolution with fixed normalization."""

    def __init__(self, irreps: o3.Irreps, config: ModelConfig, cutoff: float):
        super().__init__()
        self.irreps = irreps
        self.cutoff = cutoff
        self.lmax = config.lmax
        self.origin_scale = config.origin_scale
        self.sh_irreps = o3.Irreps.spherical_harmonics(config.lmax)
        self.radial = RadialBasis(config.num_radial, cutoff, config.origin_scale)
        instructions = [
            (i, j, k, "uvu", True)
            for i, (_, ir1) in enumerate(irreps)
            for j, (_, ir2) in enumerate(self.sh_irreps)
            for k, (_, ir_out) in enumerate(irreps)
            if ir_out in ir1 * ir2
        ]
        self.tp = o3.TensorProduct(
            irreps, self.sh_irreps, irreps, instructions,
            internal_weights=False, shared_weights=False,
        )
        self.source_mix = o3.Linear(irreps, irreps)
        self.radial_mlp = nn.Sequential(
            nn.Linear(config.num_radial, config.radial_hidden),
            nn.SiLU(),
            nn.Linear(config.radial_hidden, self.tp.weight_numel),
        )
        self.output_mix = o3.Linear(irreps, irreps)
        self.normalization = math.sqrt(config.avg_num_neighbors)

    def forward(
        self, features: Tensor, vectors: Tensor, edges: EdgeIndex, num_targets: int
    ) -> Tensor:
        aggregate = features.new_zeros((num_targets, self.irreps.dim))
        if edges.source.numel():
            radial, envelope = self.radial(vectors)
            # Smoothly normalized directions preserve high-l resolution away
            # from the origin without an undefined direction at r=0.
            directions = vectors / torch.sqrt(
                vectors.square().sum(-1, keepdim=True) + self.origin_scale**2
            )
            harmonics = o3.spherical_harmonics(
                list(range(self.lmax + 1)), directions,
                normalize=False, normalization="component",
            )
            weights = self.radial_mlp(radial) * envelope[:, None]
            messages = self.tp(self.source_mix(features)[edges.source], harmonics, weights)
            aggregate = aggregate.index_add(0, edges.target, messages)
        # Fixed normalization keeps fields independent of query batch size and
        # avoids neighbor-count jumps when an edge crosses the smooth cutoff.
        return self.output_mix(aggregate / self.normalization)


class TensorCorrelations(nn.Module):
    """Learned degree-1/2/3 correlations of the aggregated neighbor features.

    Products are channelwise with equivariant channel mixing on each degree.
    Truncating intermediate angular degrees makes this a compact correlation
    network, not a complete ACE basis or MACE's symmetric contraction.
    """

    def __init__(self, irreps: o3.Irreps, order: int):
        super().__init__()
        self.order = order
        self.linear = o3.Linear(irreps, irreps)
        self.products = nn.ModuleList()
        self.mixes = nn.ModuleList()
        instructions = [
            (i, j, k, "uuu", True)
            for i, (_, ir1) in enumerate(irreps)
            for j, (_, ir2) in enumerate(irreps)
            for k, (_, ir_out) in enumerate(irreps)
            if ir_out in ir1 * ir2
        ]
        for _ in range(order - 1):
            self.products.append(o3.TensorProduct(irreps, irreps, irreps, instructions))
            self.mixes.append(o3.Linear(irreps, irreps))

    def forward(self, features: Tensor) -> Tensor:
        term = features
        result = self.linear(features)
        for product, mix in zip(self.products, self.mixes):
            term = product(term, features)
            result = result + mix(term)
        return result / math.sqrt(self.order)


class ScalarGate(nn.Module):
    """Even-scalar gates scale whole irreps; never activate tensor components."""

    def __init__(self, irreps: o3.Irreps):
        super().__init__()
        self.irreps = irreps
        self.channels = irreps[0].mul
        self.gates = nn.Linear(self.channels, self.channels * (len(irreps) - 1)) \
            if len(irreps) > 1 else None

    def forward(self, features: Tensor) -> Tensor:
        scalars = features[:, :self.channels]
        outputs = [torch.nn.functional.silu(scalars)]
        if self.gates is not None:
            gates = 2 * torch.sigmoid(self.gates(scalars))
            for i, ((mul, ir), slc) in enumerate(zip(self.irreps, self.irreps.slices())):
                if i == 0:
                    continue
                block = features[:, slc].reshape(-1, mul, ir.dim)
                gate = gates[:, (i - 1) * mul:i * mul, None]
                outputs.append((block * gate).reshape(-1, mul * ir.dim))
        return torch.cat(outputs, dim=-1)


class AtomicInteraction(nn.Module):
    def __init__(self, irreps: o3.Irreps, config: ModelConfig):
        super().__init__()
        self.message = TensorMessage(irreps, config, config.atom_cutoff)
        self.self_connection = o3.Linear(irreps, irreps)
        self.correlations = TensorCorrelations(irreps, config.correlation)
        self.gate = ScalarGate(irreps)

    def forward(self, features: Tensor, vectors: Tensor, edges: EdgeIndex) -> Tensor:
        local = self.message(features, vectors, edges, features.shape[0])
        local = (local + self.self_connection(features)) / math.sqrt(2)
        return (features + self.gate(self.correlations(local))) / math.sqrt(2)


class WISP(nn.Module):
    """Parameters of the field network: species embedding, atomic interaction
    layers, query message, query correlations and the scalar readout.

    ``spin_model.SpinWISP`` adds the moment input and the far-field branch and
    defines the forward pass.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.irreps = field_irreps(cfg.channels, cfg.lmax)
        self.embedding = nn.Embedding(cfg.max_atomic_number + 1, cfg.channels, padding_idx=0)
        self.interactions = nn.ModuleList([
            AtomicInteraction(self.irreps, cfg) for _ in range(cfg.num_interactions)
        ])
        self.query_message = TensorMessage(self.irreps, cfg, cfg.query_cutoff)
        self.query_correlations = TensorCorrelations(self.irreps, cfg.query_correlation)
        self.query_gate = ScalarGate(self.irreps)
        # Scalar contractions of every angular block are retained alongside 0e
        # channels. This explicitly exposes query-centered angular correlations.
        readout_size = cfg.channels * (cfg.lmax + 2)
        self.readout = nn.Sequential(
            nn.Linear(readout_size, cfg.radial_hidden),
            nn.SiLU(),
            nn.Linear(cfg.radial_hidden, 1),
        )
