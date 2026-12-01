"""VASP structure and ELF files, and the grid convention shared by all of WISP.

Positions and row-vector lattice vectors are in angstroms. A grid of shape
(nx, ny, nz) is stored in C order; point (i, j, k) lies at the fractional
coordinates (i/nx, j/ny, k/nz), and the end point is not repeated. VASP writes
volumetric data with x running fastest; readers and writers here convert to and
from that order. ELF values are never rescaled by the cell volume.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

import numpy as np
import torch
from torch import Tensor

from .geometry import AtomicStructure

_ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I "
    "Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md "
    "No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_ATOMIC_NUMBERS = {symbol: i + 1 for i, symbol in enumerate(_ELEMENTS)}


def _grid_shape(grid_shape: Iterable[int]) -> tuple[int, int, int]:
    shape = tuple(grid_shape)
    if len(shape) != 3 or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0
        for n in shape
    ):
        raise ValueError("grid_shape must contain three positive integers")
    if math.prod(shape) > np.iinfo(np.int64).max:
        raise ValueError("grid is too large for int64 indexing")
    return tuple(int(n) for n in shape)


# The two settings of the reference calculations that fix their FFT grid, and VASP's unit conversions.
ENCUT = 680.0                                # eV; PREC = Accurate
_RYTOEV, _AUTOA = 13.605826, 0.529177249     # eV per rydberg, angstrom per bohr


def vasp_grid(structure: AtomicStructure) -> tuple[int, int, int]:
    """The grid of a VASP ELFCAR for this cell with ENCUT = 680 eV and PREC = Accurate.

    VASP writes the ELF on its FFT grid (NGX, NGY, NGZ). With PREC = Accurate, a cell
    vector of length a receives 4 G a / (2 pi) + 1/2 points, rounded down, where G is
    the plane-wave cutoff, and then the next even number without a prime factor above 7.
    With the two settings of the reference calculations this rule returns the grid of
    all 409,542 records of the dataset.
    """
    shape = []
    for length in structure.cell.norm(dim=1).tolist():
        points = max(2, int(4 * math.sqrt(ENCUT / _RYTOEV) * length / (2 * math.pi * _AUTOA) + 0.5))
        while points % 2 or max(_prime_factors(points)) > 7:
            points += 1
        shape.append(points)
    return tuple(shape)


def _prime_factors(number: int) -> list[int]:
    factors, divisor = [], 2
    while number > 1:
        while number % divisor == 0:
            factors.append(divisor)
            number //= divisor
        divisor += 1
    return factors


def grid_points(
    structure: AtomicStructure,
    grid_shape: Iterable[int],
    indices: Tensor | Iterable[int] | None = None,
) -> Tensor:
    """Cartesian queries aligned with ``values.reshape(-1)`` in C order."""
    shape = _grid_shape(grid_shape)
    size = math.prod(shape)
    device, dtype = structure.cell.device, structure.cell.dtype
    if indices is None:
        index = torch.arange(size, dtype=torch.long, device=device)
    else:
        index = torch.as_tensor(indices, device=device)
        if index.ndim != 1 or index.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
        ):
            raise ValueError("indices must be a one-dimensional integer sequence")
        index = index.long()
        if bool((index < 0).any()) or bool((index >= size).any()):
            raise ValueError("grid index is out of range")
    nx, ny, nz = shape
    integer_coordinates = torch.stack(
        (index // (ny * nz), (index // nz) % ny, index % nz), dim=-1
    )
    fractional = integer_coordinates.to(dtype) / torch.tensor(shape, dtype=dtype, device=device)
    return fractional @ structure.cell


def _line(handle: TextIO, description: str, *, skip_blank: bool = False) -> str:
    while True:
        line = handle.readline()
        if not line:
            raise ValueError(f"the file ends while reading {description}")
        if not skip_blank or line.strip():
            return line.strip()


def _floats(tokens: list[str], description: str) -> np.ndarray:
    try:
        result = np.asarray([float(token.replace("D", "E").replace("d", "e")) for token in tokens])
    except ValueError as exc:
        raise ValueError(f"invalid {description}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite {description}")
    return result


def _dimensions(line: str) -> tuple[int, int, int]:
    tokens = line.split()
    try:
        if len(tokens) != 3:
            raise ValueError
        return _grid_shape(tuple(int(token) for token in tokens))
    except ValueError as exc:
        raise ValueError(f"expected three ELF grid dimensions, got {line!r}") from exc


def _read_grid(handle: TextIO, shape: tuple[int, int, int]) -> np.ndarray:
    count = math.prod(shape)
    # VASP writes x fastest, unlike WISP's C-order z-fastest flattened arrays.
    flat = np.empty(count, dtype=np.float64)
    offset = 0
    while offset < count:
        line = _line(handle, "ELF values", skip_blank=True)
        values = _floats(line.split(), "ELF values")
        if offset + len(values) > count:
            raise ValueError("ELFCAR grid contains more values than its dimensions specify")
        flat[offset:offset + len(values)] = values
        offset += len(values)
    result = flat.reshape(shape, order="F").copy(order="C")
    if np.any((result < 0) | (result > 1)):
        raise ValueError("ELFCAR values must lie in [0, 1]; no volume scaling is applied")
    return result


@dataclass(frozen=True)
class ELFHeader:
    structure: AtomicStructure
    shape: tuple[int, int, int]
    species: tuple[str, ...]
    counts: tuple[int, ...]
    comment: str


def _read_structure_block(handle: TextIO) -> tuple[AtomicStructure, tuple[str, ...], tuple[int, ...], str]:
    """The POSCAR part of a VASP file: comment, scale, cell, species, counts and positions."""
    comment = _line(handle, "comment")
    scale = _floats(_line(handle, "scale").split(), "POSCAR scale")
    if len(scale) not in (1, 3) or np.any(scale == 0) or (len(scale) == 3 and np.any(scale < 0)):
        raise ValueError("POSCAR scale must be one nonzero or three positive values")
    raw_cell = []
    for _ in range(3):
        tokens = _line(handle, "lattice vector").split()
        if len(tokens) < 3:
            raise ValueError("lattice vectors need three coordinates")
        raw_cell.append(_floats(tokens[:3], "lattice vector"))
    raw_cell = np.asarray(raw_cell)
    volume = abs(np.linalg.det(raw_cell))
    if not np.isfinite(volume) or volume <= 1e-12:
        raise ValueError("the cell is singular")
    if len(scale) == 1 and scale[0] < 0:
        scale = np.asarray([(abs(scale[0]) / volume) ** (1.0 / 3.0)])
    cell = raw_cell * scale
    # 'Mn_pv', 'MN' and 'Mn_pv/f474ac0d' (POTCAR names, with a hash in recent VASP) all name Mn.
    symbols = [token.split("/")[0].split("_")[0].capitalize()
               for token in _line(handle, "element symbols").split()]
    if not symbols or any(symbol not in _ATOMIC_NUMBERS for symbol in symbols):
        raise ValueError("line 6 must list the element symbols (VASP 5 format); "
                         "files without that line are not supported")
    try:
        counts = [int(value) for value in _line(handle, "species counts").split()]
    except ValueError as exc:
        raise ValueError("invalid species counts") from exc
    if len(counts) != len(symbols) or any(n < 0 for n in counts) or sum(counts) <= 0:
        raise ValueError("species counts must match symbols and contain at least one atom")
    mode = _line(handle, "coordinate mode", skip_blank=True).lower()
    if mode.startswith("s"):
        mode = _line(handle, "coordinate mode after Selective Dynamics").lower()
    if not mode or mode[0] not in "dck":
        raise ValueError("coordinate mode must be Direct or Cartesian")
    coordinates = []
    for _ in range(sum(counts)):
        tokens = _line(handle, "atomic coordinates").split()
        if len(tokens) < 3:
            raise ValueError("atomic positions need three coordinates")
        coordinates.append(_floats(tokens[:3], "atomic coordinates"))
    coordinates = np.asarray(coordinates)
    positions = coordinates @ cell if mode.startswith("d") else coordinates * scale
    structure = AtomicStructure(
        numbers=torch.tensor([
            _ATOMIC_NUMBERS[symbol] for symbol, count in zip(symbols, counts) for _ in range(count)
        ], dtype=torch.long),
        positions=torch.from_numpy(positions.copy()),
        cell=torch.from_numpy(cell.copy()),
        pbc=torch.ones(3, dtype=torch.bool),
    )
    return structure, tuple(symbols), tuple(counts), comment


def _read_elfcar_header(handle: TextIO) -> ELFHeader:
    structure, symbols, counts, comment = _read_structure_block(handle)
    shape = _dimensions(_line(handle, "grid dimensions", skip_blank=True))
    return ELFHeader(structure, shape, symbols, counts, comment)


def is_vasp_structure(path: str | Path) -> bool:
    """Whether lines 2 to 5 of a file are a POSCAR scale and three lattice vectors."""
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        lines = [handle.readline() for _ in range(5)]
    try:
        scale = _floats(lines[1].split(), "scale")
        vectors = [_floats(line.split()[:3], "lattice vector") for line in lines[2:]]
    except ValueError:
        return False
    return len(scale) in (1, 3) and all(len(vector) == 3 for vector in vectors)


def read_structure_file(path: str | Path) -> tuple[AtomicStructure, tuple[int, int, int] | None]:
    """Read the structure of a POSCAR, CONTCAR, ELFCAR, CHGCAR or similar VASP file.

    The second value is the grid of a volumetric file, or None for a plain
    structure file. Anything after the positions that is not a line of three
    integers (velocities, predictor-corrector data) is ignored.
    """
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        structure = _read_structure_block(handle)[0]
        for line in handle:
            tokens = line.split()
            if tokens:
                if len(tokens) == 3 and all(token.isdigit() for token in tokens):
                    return structure, _dimensions(line)
                break
    return structure, None


def _read_elfcar_datasets(path: Path) -> tuple[ELFHeader, list[np.ndarray]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        header = _read_elfcar_header(handle)
        shape = header.shape
        grids = [_read_grid(handle, shape)]
        for line in handle:
            if not line.strip():
                continue
            next_shape = _dimensions(line.strip())
            if next_shape != shape:
                raise ValueError("spin-channel grid dimensions do not match")
            if len(grids) >= 2:
                raise ValueError("more than two ELF datasets are unsupported")
            grids.append(_read_grid(handle, shape))
    return header, grids


def read_elfcar(path: str | Path) -> tuple[AtomicStructure, np.ndarray]:
    """Read an ELFCAR: the structure and the values as [nx, ny, nz, datasets].

    A spin-polarized VASP calculation writes two datasets, spin-up then spin-down.
    """
    header, grids = _read_elfcar_datasets(Path(path))
    return header.structure, np.stack(grids, axis=-1)


def save_elfcar(path: str | Path, structure: AtomicStructure, values: np.ndarray, comment: str,
                overwrite: bool = False) -> None:
    """Write one grid [nx, ny, nz], or spin-up then spin-down [nx, ny, nz, 2], as an ELFCAR.

    Atoms are grouped by element, as the format requires, in order of first
    appearance. The file is written under a temporary name and then renamed.
    """
    path = Path(path)
    values = np.asarray(values)
    if values.ndim not in (3, 4) or (values.ndim == 4 and values.shape[-1] != 2):
        raise ValueError("an ELFCAR holds one 3D grid, or a last dimension of two for spin-up and spin-down")
    _grid_shape(values.shape[:3])
    if values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError("ELF values must be finite floating-point numbers")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; choose another name or pass overwrite=True")
    numbers = structure.numbers.tolist()
    species = list(dict.fromkeys(numbers))
    order = [i for z in species for i, number in enumerate(numbers) if number == z]
    cell = structure.cell.detach().cpu().double().numpy()
    positions = structure.positions.detach().cpu().double().numpy()[order]
    grids = [values] if values.ndim == 3 else [values[..., 0], values[..., 1]]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w") as handle:
            handle.write(f"{comment}\n1.0\n")
            for vector in cell:
                handle.write(" ".join(f"{x:.17g}" for x in vector) + "\n")
            handle.write(" ".join(_ELEMENTS[z - 1] for z in species) + "\n")
            handle.write(" ".join(str(numbers.count(z)) for z in species) + "\nCartesian\n")
            for position in positions:
                handle.write(" ".join(f"{x:.17g}" for x in position) + "\n")
            for grid in grids:
                handle.write("\n" + " ".join(map(str, grid.shape)) + "\n")
                flat = np.asarray(grid, dtype=np.float64).ravel(order="F")  # VASP stores x fastest
                for start in range(0, len(flat), 5):
                    handle.write(" ".join(f"{x:.17E}" for x in flat[start:start + 5]) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
