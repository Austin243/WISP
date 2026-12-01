"""Load a WISP model and predict the spin-resolved ELF of a periodic structure.

The two spin channels come from one network evaluated with the site moments and
with their reversal. Without supplied moments a separate network predicts them
from the geometry. Lengths are in angstroms and moments in Bohr magnetons.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .geometry import AtomicStructure, build_atom_graph, edge_vectors
from .model import ModelConfig, quiet_torchscript
from .spin_model import MAX_MOMENT_MUB, SpinWISP, build_spin_model, predict_spin_grid
from .vasp import (
    _ELEMENTS,
    grid_points,
    is_vasp_structure,
    read_structure_file,
    save_elfcar,
    vasp_grid,
)

SCHEMA = "wisp.spin.checkpoint.v1"
DEFAULT_MAX_EDGES = 20_000
RARE_ELEMENT = 1_000      # warn below this many training structures
SHORT_DISTANCE = 0.5      # angstrom; warn when two atoms are closer


def bundled_weights() -> Path:
    """The WISP checkpoint shipped with the package."""
    return Path(__file__).parent / "weights" / "wisp-v1.pt"


def load_model(checkpoint: str | os.PathLike | None = None, device: str = "cpu") -> SpinWISP:
    """Load the bundled WISP weights, or a checkpoint written by ``wisp.train_spin``."""
    path = Path(checkpoint) if checkpoint is not None else bundled_weights()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as error:
        raise ValueError(f"cannot read {path} as a WISP checkpoint") from error
    if (not isinstance(payload, dict) or payload.get("schema") != SCHEMA
            or payload.get("channels") != ["up", "down"]):
        raise ValueError(f"{path} is not a WISP checkpoint ({SCHEMA})")
    with quiet_torchscript():
        model = build_spin_model(ModelConfig(**payload["model_config"]), payload.get("training_config", {}))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    try:
        target = torch.device(device)
    except RuntimeError:
        raise ValueError(f"unknown device {device!r}; use cpu or cuda") from None
    try:
        model.to(target).eval()
    except (RuntimeError, AssertionError) as error:
        raise ValueError(f"device {device!r} is not available: {str(error).splitlines()[0]}") from None
    # Number of training structures that contain each element, when the checkpoint records it.
    model.element_counts = {int(z): int(n) for z, n in payload.get("training_elements", {}).items()}
    return model


def as_structure(source) -> AtomicStructure:
    """Convert a file path, an ``ase.Atoms`` or a pymatgen ``Structure`` to an AtomicStructure."""
    if isinstance(source, AtomicStructure):
        return source
    if isinstance(source, (str, os.PathLike)):
        return _read(source)[0]
    if hasattr(source, "get_atomic_numbers") and hasattr(source, "get_pbc"):      # ase.Atoms
        if not all(source.get_pbc()):
            raise ValueError("WISP needs a structure that is periodic in all three directions; for a slab "
                             "or a molecule, use a cell with a vacuum layer and set pbc=True")
        numbers, positions, cell = source.get_atomic_numbers(), source.get_positions(), np.asarray(source.cell)
    elif hasattr(source, "cart_coords") and hasattr(source, "lattice"):           # pymatgen Structure
        if not getattr(source, "is_ordered", True):
            raise ValueError("structures with partial occupancies are not supported")
        numbers, positions, cell = source.atomic_numbers, source.cart_coords, source.lattice.matrix
    else:
        raise TypeError("the structure must be a file path, wisp.AtomicStructure, ase.Atoms or pymatgen Structure")
    return AtomicStructure(torch.as_tensor(np.asarray(numbers), dtype=torch.long),
                           torch.as_tensor(np.array(positions, dtype=np.float64)),
                           torch.as_tensor(np.array(cell, dtype=np.float64)),
                           torch.ones(3, dtype=torch.bool))


def _read(path: str | os.PathLike) -> tuple[AtomicStructure, tuple[int, int, int] | None]:
    """A structure file and, for a VASP volumetric file, its grid."""
    path = Path(path)
    if is_vasp_structure(path):       # recognized from the content, whatever the file is called
        return read_structure_file(path)
    try:
        from ase.io import read
    except ImportError:
        raise ValueError(f"{path} is not a POSCAR-type file; other formats are read with ASE "
                         "(pip install ase)") from None
    try:
        atoms = read(path)
    except Exception as error:
        detail = f" ({error})" if str(error) else ""
        raise ValueError(f"cannot read {path} as a structure file{detail}") from None
    return as_structure(atoms), None


def read_structure(path: str | os.PathLike) -> AtomicStructure:
    """Read a POSCAR, CONTCAR, ELFCAR or CHGCAR; other formats are read with ASE if it is installed."""
    return _read(path)[0]


def parse_magmom(text: str, count: int) -> list[float]:
    """Expand VASP-style site moments such as '2*2.2 -2.2 4*0' into one value per atom."""
    values = []
    for token in text.replace(",", " ").split():
        repeat, _, value = token.rpartition("*")
        try:
            values.extend([float(value)] * (int(repeat) if repeat else 1))
        except ValueError:
            raise ValueError(f"cannot read the site moment {token!r}") from None
    if len(values) != count:
        raise ValueError(f"{len(values)} moments for {count} atoms")
    return values


def checked_moments(moments, count: int) -> list[float] | None:
    """Site moments as a list, from a list or a VASP-style string; None stays None."""
    if moments is None:
        return None
    values = parse_magmom(moments, count) if isinstance(moments, str) else [float(m) for m in moments]
    if len(values) != count:
        raise ValueError(f"{len(values)} moments for {count} atoms")
    largest = max((abs(m) for m in values), default=0.0)
    if not math.isfinite(largest) or largest > MAX_MOMENT_MUB:
        raise ValueError(f"a site moment of {largest:g} muB is outside the range of the model, "
                         f"which accepts up to {MAX_MOMENT_MUB:g} muB per site")
    return values


def _warn_about_inputs(model: SpinWISP, structure: AtomicStructure) -> None:
    counts = getattr(model, "element_counts", None)
    for number in sorted(set(structure.numbers.tolist())) if counts else ():
        seen, symbol = counts.get(number, 0), _ELEMENTS[number - 1]
        if seen == 0:
            warnings.warn(f"{symbol} was not in the training data; predictions for it are untested", stacklevel=3)
        elif seen < RARE_ELEMENT:
            warnings.warn(f"{symbol} appears in only {seen} training structure{'s' if seen > 1 else ''}; "
                          "predictions for it are poorly constrained", stacklevel=3)
    precise = structure.to(device="cpu", dtype=torch.float64)
    close = build_atom_graph(precise, SHORT_DISTANCE)
    if close.num_edges:
        shortest = float(edge_vectors(precise, precise.positions, close).norm(dim=1).min())
        warnings.warn(f"two atoms are only {shortest:.2f} angstrom apart; check the structure", stacklevel=3)


@dataclass(frozen=True)
class Prediction:
    """Predicted ELF on a grid. Point (i, j, k) lies at (i/nx, j/ny, k/nz) in fractional coordinates."""

    structure: AtomicStructure
    up: np.ndarray                # [nx, ny, nz], spin-up ELF
    down: np.ndarray              # [nx, ny, nz], spin-down ELF
    moments: np.ndarray           # [atoms], the site moments the field network received
    moments_predicted: bool       # True when the moments came from the moment network

    @property
    def average(self) -> np.ndarray:
        """Arithmetic average of the two spin channels."""
        return 0.5 * (self.up + self.down)


def predict_points(structure, points, *, moments=None, model: SpinWISP | None = None,
                   max_edges: int = DEFAULT_MAX_EDGES, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Spin-up and spin-down ELF at Cartesian points [M, 3]; returns values [M, 2] and the moments used.

    ``moments`` are signed collinear site moments in the order of the atoms, as a
    sequence or a VASP-style string such as '2*2.2 4*0'. Without them the moment
    network predicts them; the two channels are then best used as their average,
    because the geometry does not fix which spin is the majority. Moments stored on
    an ``ase.Atoms`` or a pymatgen ``Structure`` are not read.
    """
    model = load_model() if model is None else model
    structure = as_structure(structure)
    moments = checked_moments(moments, structure.num_atoms)
    points = torch.as_tensor(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    if type(max_edges) is not int or max_edges < 1:
        raise ValueError("max_edges must be a positive integer")
    _warn_about_inputs(model, structure)
    with quiet_torchscript():
        values, used = predict_spin_grid(model, structure, points, moments, max_edges=max_edges,
                                         progress=progress)
    return values.numpy(), used.numpy()


def predict(structure, *, moments=None, model: SpinWISP | None = None,
            max_edges: int = DEFAULT_MAX_EDGES, progress=None) -> Prediction:
    """Predict the ELF of a structure on its grid.

    ``structure`` is a file path, an AtomicStructure, an ``ase.Atoms`` or a pymatgen
    ``Structure``. The grid is the one that VASP uses for the cell with the settings
    of the training data, ENCUT = 680 eV and PREC = Accurate (``vasp_grid``), which is
    the grid of the corresponding DFT ELFCAR. An ELFCAR or CHGCAR given as the
    structure keeps the grid stored in it. For other positions use ``predict_points``.
    """
    file_grid = None
    if isinstance(structure, (str, os.PathLike)):
        structure, file_grid = _read(structure)
    structure = as_structure(structure)
    shape = file_grid or vasp_grid(structure)
    points = grid_points(structure.to(dtype=torch.float64), shape)
    values, used = predict_points(structure, points, moments=moments, model=model, max_edges=max_edges,
                                  progress=progress)
    return Prediction(structure, values[:, 0].reshape(shape), values[:, 1].reshape(shape), used,
                      moments is None)


def write_elfcar(path: str | os.PathLike, prediction: Prediction, spin_polarized: bool = False,
                 overwrite: bool = False) -> None:
    """Write the channel average, or spin-up then spin-down, in VASP's ELFCAR format.

    Call the file ELFCAR or let it end in .ELFCAR: VESTA uses the name to decide
    that the values are not a density to be divided by the cell volume.
    """
    if spin_polarized:
        values, channels = np.stack((prediction.up, prediction.down), axis=-1), "spin-up, spin-down"
        if prediction.moments_predicted:
            warnings.warn("the site moments were predicted from the geometry: which channel is spin-up is "
                          "arbitrary, and the magnetic state may not be the one you have in mind. Use the "
                          "average of the channels, or supply the moments", stacklevel=2)
    else:
        values, channels = prediction.average, "average of the spin channels"
    moments = "predicted" if prediction.moments_predicted else "given"
    save_elfcar(path, prediction.structure, values, f"WISP predicted ELF; {channels}; site moments {moments}",
                overwrite)
