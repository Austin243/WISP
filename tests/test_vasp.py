from pathlib import Path

import numpy as np
import pytest
import torch

from wisp.geometry import AtomicStructure
from wisp.vasp import grid_points, read_elfcar


def structure():
    return AtomicStructure(
        numbers=torch.tensor([8, 1], dtype=torch.long),
        positions=torch.tensor([[0.1, 0.2, 0.3], [1.0, 0.7, 0.5]], dtype=torch.float64),
        cell=torch.tensor([[2.0, 0.2, 0.1], [0.3, 3.0, 0.4], [0.5, 0.6, 4.0]], dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
    )


def test_grid_order_triclinic_and_indices():
    atoms = structure()
    shape = (2, 3, 4)
    expected_fractional = torch.tensor(
        [[i / 2, j / 3, k / 4] for i in range(2) for j in range(3) for k in range(4)],
        dtype=torch.float64,
    )
    expected = expected_fractional @ atoms.cell
    assert torch.allclose(grid_points(atoms, shape), expected)
    indices = torch.tensor([23, 1, 12, 1])
    assert torch.allclose(grid_points(atoms, shape, indices), expected[indices])
    assert grid_points(atoms, shape, torch.empty(0, dtype=torch.long)).shape == (0, 3)
    with pytest.raises(ValueError, match="out of range"):
        grid_points(atoms, shape, [24])
    with pytest.raises(ValueError, match="integer"):
        grid_points(atoms, shape, [1.5])


def write_elfcar(
    path: Path,
    grids,
    *,
    scale="1.0",
    cell="2 0 0\n0 3 0\n0 0 4",
    mode="Direct",
    position="0.25 0.5 0.75",
    selective=False,
    symbols="He",
):
    lines = ["synthetic fixture", scale, cell, symbols, "1"]
    if selective:
        lines.append("Selective dynamics")
    lines.extend([mode, position, ""])
    for grid in grids:
        lines.append(" ".join(str(n) for n in grid.shape))
        flat = np.asarray(grid).reshape(-1, order="F")
        for start in range(0, len(flat), 5):
            lines.append(" ".join(f"{v:.12E}" for v in flat[start:start + 5]))
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def test_elfcar_x_fastest_order_and_no_volume_scaling(tmp_path):
    values = np.arange(24, dtype=float).reshape(2, 3, 4) / 24
    path = tmp_path / "ELFCAR"
    write_elfcar(path, [values])
    atoms, read = read_elfcar(path)
    assert read.shape == (2, 3, 4, 1)
    np.testing.assert_allclose(read[..., 0], values, atol=1e-12, rtol=0)
    assert read[1, 0, 0, 0] == pytest.approx(0.5)
    assert torch.equal(atoms.numbers, torch.tensor([2]))
    assert torch.allclose(atoms.positions, torch.tensor([[0.5, 1.5, 3.0]], dtype=torch.float64))


def test_elfcar_spin_channels_are_up_then_down(tmp_path):
    up, down = np.full((2, 3, 1), 0.9), np.full((2, 3, 1), 0.2)
    path = tmp_path / "ELFCAR"
    write_elfcar(path, [up, down])
    _, read = read_elfcar(path)
    assert read.shape == (2, 3, 1, 2)
    np.testing.assert_array_equal(read[..., 0], up)
    np.testing.assert_array_equal(read[..., 1], down)


def test_malformed_later_dataset_is_not_hidden(tmp_path):
    path = tmp_path / "ELFCAR"
    write_elfcar(path, [np.zeros((2, 3, 1)), np.zeros((3, 3, 1))])
    with pytest.raises(ValueError, match="dimensions do not match"):
        read_elfcar(path)
    write_elfcar(path, [np.zeros((2, 3, 1))] * 3)
    with pytest.raises(ValueError, match="more than two"):
        read_elfcar(path)


def test_elfcar_coordinate_scaling_and_selective_dynamics(tmp_path):
    path = tmp_path / "ELFCAR"
    write_elfcar(path, [np.zeros((1, 1, 1))], scale="-192", mode="Cartesian", selective=True,
                  position="0.25 0.5 0.75 T F T")
    atoms, _ = read_elfcar(path)
    assert torch.det(atoms.cell).item() == pytest.approx(192)
    assert torch.allclose(atoms.positions, torch.tensor([[0.5, 1.0, 1.5]], dtype=torch.float64))
    write_elfcar(path, [np.zeros((1, 1, 1))], scale="2 3 4", mode="Cartesian")
    atoms, _ = read_elfcar(path)
    assert torch.allclose(atoms.positions, torch.tensor([[0.5, 1.5, 3.0]], dtype=torch.float64))


def test_elfcar_rejects_missing_symbols_truncation_and_invalid_values(tmp_path):
    path = tmp_path / "ELFCAR"
    write_elfcar(path, [np.zeros((1, 1, 1))], symbols="1")
    with pytest.raises(ValueError, match="element symbols"):
        read_elfcar(path)
    write_elfcar(path, [np.full((1, 1, 1), 2.0)])
    with pytest.raises(ValueError, match="no volume scaling"):
        read_elfcar(path)
    write_elfcar(path, [np.zeros((2, 3, 4))])
    path.write_text("\n".join(path.read_text().splitlines()[:-3]) + "\n")
    with pytest.raises(ValueError, match="file ends"):
        read_elfcar(path)
