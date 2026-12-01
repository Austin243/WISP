"""WISP: spin-resolved electron localization function from atomic structure."""

__version__ = "1.0.0"

from .geometry import AtomicStructure
from .inference import (
    Prediction,
    as_structure,
    bundled_weights,
    load_model,
    parse_magmom,
    predict,
    predict_points,
    read_structure,
    write_elfcar,
)
from .vasp import read_elfcar, vasp_grid

__all__ = [
    "AtomicStructure",
    "Prediction",
    "as_structure",
    "bundled_weights",
    "load_model",
    "parse_magmom",
    "predict",
    "predict_points",
    "read_elfcar",
    "read_structure",
    "vasp_grid",
    "write_elfcar",
]
