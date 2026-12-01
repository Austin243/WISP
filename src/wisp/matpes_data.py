"""The training-data format: one float32 array per structure and a JSON manifest.

Each array is C-order float32 of shape [nx, ny, nz, 2] with the native spin-up
and spin-down ELF of one calculation, unclipped. The manifest lists every
record with its geometry (from the full-precision POSCAR), grid shape, split and
parent group; a parent and all structures derived from it stay in one split.
Loading a manifest never reads an array.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import subprocess
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, TextIO

import numpy as np

from .vasp import _dimensions, _read_elfcar_header


@dataclass(frozen=True)
class NativeSpinRecord:
    id: str
    source_index: int
    group: str
    split: str
    path: Path
    shape: tuple[int, int, int]
    numbers: list[int]
    positions: list[list[float]]
    cell: list[list[float]]
    source_collection: str
    moment_verification: str
    metadata: dict[str, Any]
    data_root: Path

    @property
    def natoms(self) -> int:
        return len(self.numbers)


def load_native_manifest(path: str | Path) -> tuple[dict[str, Any], list[NativeSpinRecord]]:
    """Return common metadata and lazy records; enforce whole-parent splits."""
    path = Path(path).resolve()
    with path.open() as handle:
        doc = json.load(handle)
    if doc.get("schema_version") != 1 or not isinstance(doc.get("records"), list):
        raise ValueError("paired native manifest requires schema_version=1 and records")
    root_value = doc.get("data_root")
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("paired native manifest requires data_root")
    root = (path.parent / root_value).resolve()
    records, ids, indices, paths, groups = [], set(), set(), set(), {}
    for row in doc["records"]:
        mid, group, split = row["id"], row["group"], row["split"]
        index = row["source_index"]
        if not isinstance(mid, str) or not mid or not isinstance(group, str) or not group:
            raise ValueError("record IDs and parent groups must be nonempty strings")
        if type(index) is not int or index < 0 or split not in {"train", "val", "test"}:
            raise ValueError(f"invalid source index or split for {mid}")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".npy":
            raise ValueError(f"record path must be a relative NPY below data_root: {mid}")
        normalized = str(relative)
        if mid in ids or index in indices or normalized in paths:
            raise ValueError(f"duplicate ID, source index, or array path: {mid}")
        if group in groups and groups[group] != split:
            raise ValueError(f"parent group crosses splits: {group}")
        ids.add(mid)
        indices.add(index)
        paths.add(normalized)
        groups[group] = split
        shape = tuple(row["shape"])
        if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f"invalid grid shape for {mid}")
        numbers, positions, cell = row["numbers"], row["positions"], row["cell"]
        p, c = np.asarray(positions), np.asarray(cell)
        if (not numbers or any(type(n) is not int or not 1 <= n <= 118 for n in numbers)
                or p.shape != (len(numbers), 3) or c.shape != (3, 3)
                or not np.isfinite(p).all() or not np.isfinite(c).all()
                or abs(np.linalg.det(c)) <= 1e-12):
            raise ValueError(f"invalid geometry for {mid}")
        records.append(NativeSpinRecord(mid, index, group, split, root / relative, shape,
                                         numbers, positions, cell, row["source_collection"],
                                         row["moment_verification"], row.get("metadata", {}), root))
    metadata = dict(doc.get("metadata", {}))
    metadata.update(schema_version=1, data_root=str(root))
    return metadata, records


@contextmanager
def _open_field(path: Path, compression: str | None) -> Iterator[TextIO]:
    compression = compression or ({".gz": "gzip", ".zst": "zstd"}.get(path.suffix, "none"))
    if compression == "gzip":
        with gzip.open(path, "rt", encoding="ascii") as handle:
            yield handle
    elif compression == "none":
        with path.open(encoding="ascii") as handle:
            yield handle
    elif compression in {"zstd", "zst", "zstandard"}:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(["zstd", "-q", "-d", "-c", "--", str(path)],
                                       stdout=subprocess.PIPE, stderr=errors)
            try:
                assert process.stdout is not None
                with io.TextIOWrapper(process.stdout, encoding="ascii") as handle:
                    yield handle
                status = process.wait()
                if status:
                    errors.seek(0)
                    raise ValueError(f"zstd decompression failed: {errors.read(4096).decode(errors='replace')}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
    else:
        raise ValueError(f"unsupported ELF compression: {compression}")


def _poscar_header(text: str):
    lines = text.splitlines()
    if len(lines) < 8:
        raise ValueError("truncated paired POSCAR")
    try:
        natoms = sum(int(token) for token in lines[6].split())
    except ValueError as exc:
        raise ValueError("paired POSCAR requires VASP5 symbols and counts") from exc
    mode = 7
    while mode < len(lines) and not lines[mode].strip():
        mode += 1
    if mode == len(lines):
        raise ValueError("truncated paired POSCAR coordinate mode")
    if lines[mode].strip().lower().startswith("s"):
        mode += 1
    end = mode + 1 + natoms
    if len(lines) < end:
        raise ValueError("truncated paired POSCAR coordinates")
    # Parse exactly its geometry with the established strict VASP header parser.
    return _read_elfcar_header(io.StringIO("\n".join(lines[:end]) + "\n\n1 1 1\n"))


class _HeaderCapture:
    def __init__(self, handle: TextIO):
        self.handle, self.lines = handle, []

    def readline(self) -> str:
        line = self.handle.readline()
        self.lines.append(line)
        return line


def _quantum(token: str) -> float:
    token = token.lower().replace("d", "e")
    mantissa, _, exponent = token.partition("e")
    # Integral lattice zeros are exact; coordinate output without decimal precision
    # must not gain a half-coordinate tolerance.
    if "." not in mantissa:
        return 0.0
    return 0.5 * 10.0 ** (int(exponent or "0") - len(mantissa.split(".")[1]))


def _verify_geometry(poscar, elf, lines: list[str]) -> None:
    if poscar.species != elf.species or poscar.counts != elf.counts:
        raise ValueError("paired POSCAR and ELFCAR species/counts differ")
    scale = np.array([float(t.replace("D", "E")) for t in lines[1].split()])
    raw = np.array([[float(t.replace("D", "E")) for t in line.split()[:3]] for line in lines[2:5]])
    if scale.size == 1 and scale[0] < 0:
        scale = np.array([(abs(scale[0]) / abs(np.linalg.det(raw))) ** (1 / 3)])
    cell_bound = np.array([[_quantum(t) for t in line.split()[:3]] for line in lines[2:5]]) * scale
    # Only the rounding unit written in the ELFCAR header is allowed, plus
    # floating-point arithmetic error. POSCAR retains all its original digits.
    a, b = poscar.structure.cell.numpy(), elf.structure.cell.numpy()
    if np.any(np.abs(a - b) > cell_bound + 2e-12 * np.maximum(1, np.abs(a))):
        raise ValueError("paired POSCAR and ELFCAR cells differ beyond printed rounding")
    mode_index = 7
    while not lines[mode_index].strip():
        mode_index += 1
    if lines[mode_index].strip().lower().startswith("s"):
        mode_index += 1
    mode = lines[mode_index].strip().lower()
    bound = np.array([[_quantum(t) for t in line.split()[:3]]
                      for line in lines[mode_index + 1:mode_index + 1 + sum(elf.counts)]])
    pa, pb = poscar.structure.positions.numpy(), elf.structure.positions.numpy()
    delta = pa @ np.linalg.inv(a) - pb @ np.linalg.inv(b)
    delta -= np.rint(delta)
    if mode.startswith("d"):
        error, tolerance = np.abs(delta), bound
    else:
        error = np.abs(delta @ a)
        tolerance = bound * scale + np.abs(pb @ np.linalg.inv(b)) @ cell_bound
    if np.any(error > tolerance + 1e-11):
        raise ValueError("paired POSCAR and ELFCAR positions differ beyond printed rounding")


def _write_grid(handle: TextIO, output: np.memmap, shape: tuple[int, int, int], spin: int) -> dict:
    total, offset = math.prod(shape), 0
    statistics = {"min": float("inf"), "max": float("-inf"),
                  "below_zero_count": 0, "above_one_count": 0, "nonfinite_count": 0}
    while offset < total:
        lines, tokens, size = [], 0, 0
        while offset + tokens < total and size < (1 << 20):
            line = handle.readline()
            if not line:
                raise ValueError("truncated native spin ELF grid")
            if not line.strip():
                continue
            tokens += len(line.split())
            if offset + tokens > total:
                raise ValueError("ELF grid contains more values than its dimensions specify")
            lines.append(line)
            size += len(line)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            try:
                values = np.fromstring("".join(lines).replace("D", "E").replace("d", "e"),
                                       dtype=np.float64, sep=" ")
            except (ValueError, DeprecationWarning) as exc:
                raise ValueError("invalid numeric ELF data") from exc
        if values.size != tokens or not np.isfinite(values).all():
            raise ValueError("invalid or nonfinite numeric ELF data")
        statistics["min"] = min(statistics["min"], float(values.min()))
        statistics["max"] = max(statistics["max"], float(values.max()))
        statistics["below_zero_count"] += int(np.count_nonzero(values < 0))
        statistics["above_one_count"] += int(np.count_nonzero(values > 1))
        # Native numerical excursions are source data, not an acceptance gate.
        # Preserve them at the declared float32 storage precision without clipping.
        with np.errstate(over="ignore"):
            stored = values.astype(np.float32)
        if not np.isfinite(stored).all():
            raise ValueError("native values cannot be represented as finite float32")
        native = np.arange(offset, offset + tokens)
        nx, ny, _ = shape
        output[native % nx, (native // nx) % ny, native // (nx * ny), spin] = stored
        offset += tokens
    return statistics


def convert_native_pair(poscar_text: str, elfcar_path: str | Path, output_path: str | Path,
                        compression: str | None = None, spin_restricted: bool = False) -> dict[str, Any]:
    """Atomically convert one native pair, streaming numeric blocks into an NPY.

    At most one 1 MiB text block and its numeric/index buffers are resident.
    The output file itself is memory mapped. Reject malformed data, including
    a missing/extra channel, without publishing a partial target file.
    ``spin_restricted`` accepts an ISPIN = 1 ELFCAR (one grid) of a nonmagnetic
    state and stores that grid as both the up and the down channel.
    """
    poscar = _poscar_header(poscar_text)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".partial", dir=output_path.parent)
    os.close(fd)
    try:
        with _open_field(Path(elfcar_path), compression) as handle:
            captured = _HeaderCapture(handle)
            header = _read_elfcar_header(captured)
            _verify_geometry(poscar, header, captured.lines)
            output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                               shape=(*header.shape, 2), fortran_order=False)
            try:
                up_statistics = _write_grid(handle, output, header.shape, 0)
                line = next((line for line in handle if line.strip()), None)
                if spin_restricted:
                    if line is not None:
                        raise ValueError("spin-restricted ELFCAR must contain exactly one grid")
                    output[..., 1] = output[..., 0]
                    down_statistics = up_statistics
                else:
                    if line is None:
                        raise ValueError("ELFCAR requires both native up and down datasets")
                    if _dimensions(line) != header.shape:
                        raise ValueError("spin-channel grid dimensions do not match")
                    down_statistics = _write_grid(handle, output, header.shape, 1)
                    if any(line.strip() for line in handle):
                        raise ValueError("unexpected data after two native ELF channels")
                output.flush()
            finally:
                del output
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"shape": list(header.shape), "numbers": poscar.structure.numbers.tolist(),
            "positions": poscar.structure.positions.tolist(), "cell": poscar.structure.cell.tolist(),
            "native_value_stats": {"up": up_statistics, "down": down_statistics}}
