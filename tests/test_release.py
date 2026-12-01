"""Checks of the released weights and of the path a user takes, by failure mode.

Weights
    the bundled file is not the released checkpoint, or carries private paths
Predictions
    the shipped weights give other values than when they were exported
Symmetry
    reversing the moments does not swap the channels; zero moments give two
    different channels; a rotated, shifted, reordered or doubled cell gives a
    different field; the result depends on how the grid is cut into passes
Structure input
    POSCAR variants are read differently; a file without element symbols or a
    file that is no structure is accepted; an ELFCAR does not supply its grid
Grid
    the automatic grid is not the grid of a DFT calculation with the settings of
    the training data; another grid can be requested; an ELFCAR or CHGCAR input
    loses its own grid; the grid order in the written file is wrong
Output
    an existing file is overwritten; the moments used are hidden; site moments
    are assigned to the wrong atoms; output files are unreadable for the group
Warnings
    elements that are rare or absent in the training data, or overlapping atoms,
    pass without notice; an ordinary run prints warnings
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import wisp
from wisp.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WEIGHTS_SHA256 = "ac63e7b0a39056bd7055d9011dd9376250a517f774636c56eead486b055ce583"
MNPD_MOMENTS = [3.951, 0.312]      # site moments of the DFT calculation of the MnPd example


@pytest.fixture(scope="module")
def model():
    return wisp.load_model()


def structure(numbers, positions, cell) -> wisp.AtomicStructure:
    return wisp.AtomicStructure(torch.tensor(numbers), torch.tensor(positions, dtype=torch.float64),
                                torch.tensor(cell, dtype=torch.float64), torch.ones(3, dtype=torch.bool))


def mnpd() -> wisp.AtomicStructure:
    return wisp.read_structure(EXAMPLES / "POSCAR_MnPd")


# Weights

def test_bundled_weights_are_the_released_checkpoint(model):
    path = wisp.bundled_weights()
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == WEIGHTS_SHA256
    assert b"/home/" not in data and b"/Users/" not in data and b"/scratch/" not in data
    field = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("moment_model."))
    moment = sum(p.numel() for p in model.moment_model.parameters())
    assert (field, moment) == (149_604, 95_393)
    assert model.far_field and model.moment_conditioning and model.enforce_spin_exchange
    assert not model.training


def test_unsupported_checkpoint_is_rejected(tmp_path):
    torch.save({"schema": "something.else"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        wisp.load_model(tmp_path / "other.pt")


# Predictions

FRACTIONS = np.array([[0.125, 0.125, 0.125], [0.5, 0.5, 0.5], [0.3, 0.1, 0.7], [0.0, 0.25, 0.5], [0.9, 0.6, 0.2]])
# Spin-up and spin-down ELF from the shipped weights at these fractional coordinates, stored when the
# weights were exported: MnPd with its site moments, and Sc5Cl8 with predicted moments.
STORED = {
    "MnPd": (MNPD_MOMENTS, [[0.296871, 0.364151], [0.045593, 0.000503], [0.209331, 0.325485],
                            [0.225429, 0.373764], [0.212887, 0.337302]]),
    "Sc5Cl8": (None, [[0.856450, 0.856882], [0.803561, 0.861944], [0.759339, 0.762928], [0.183123, 0.184914],
                      [0.120931, 0.124234]]),
}


def test_shipped_weights_give_the_stored_predictions(model):
    for name, (moments, stored) in STORED.items():
        s = wisp.read_structure(EXAMPLES / f"POSCAR_{name}")
        values, _ = wisp.predict_points(s, FRACTIONS @ s.cell.numpy(), moments=moments, model=model)
        np.testing.assert_allclose(values, stored, atol=2e-5, err_msg=name)
        assert values.dtype == np.float32
    result = wisp.predict(EXAMPLES / "POSCAR_MnPd", model=model)
    assert result.up.shape == (28, 28, 28) and result.up.dtype == np.float32
    assert result.moments_predicted and result.moments.shape == (2,)
    assert result.moments.sum() >= 0 and np.abs(result.moments).max() <= 8
    assert np.isfinite(result.up).all() and result.up.min() >= 0 and result.down.max() <= 1


# Symmetry

def points_in(cell: np.ndarray, count: int = 64, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((count, 3)) @ cell


def test_reversing_moments_swaps_the_channels(model):
    s = mnpd()
    points = points_in(s.cell.numpy())
    forward, used = wisp.predict_points(s, points, moments=MNPD_MOMENTS, model=model)
    reverse, _ = wisp.predict_points(s, points, moments=[-m for m in MNPD_MOMENTS], model=model)
    np.testing.assert_allclose(used, MNPD_MOMENTS, rtol=1e-6)
    np.testing.assert_allclose(forward[:, 0], reverse[:, 1], atol=1e-6)
    np.testing.assert_allclose(forward[:, 1], reverse[:, 0], atol=1e-6)
    assert np.abs(forward[:, 0] - forward[:, 1]).max() > 0.01   # the channels do differ in MnPd


def test_supplied_moments_outside_the_range_of_the_model_are_rejected(model):
    s = mnpd()
    points = points_in(s.cell.numpy(), count=8)
    for moments in ([10.0, 0.3], [0.0, -8.5]):          # the fields saturate beyond the training range
        with pytest.raises(ValueError, match="8"):
            wisp.predict_points(s, points, moments=moments, model=model)
    listed, _ = wisp.predict_points(s, points, moments=MNPD_MOMENTS, model=model)
    text, used = wisp.predict_points(s, points, moments="3.951 0.312", model=model)   # as for --magmom
    np.testing.assert_array_equal(text, listed)
    np.testing.assert_allclose(used, MNPD_MOMENTS, rtol=1e-6)


def test_zero_moments_give_identical_channels(model):
    s = mnpd()
    values, _ = wisp.predict_points(s, points_in(s.cell.numpy()), moments=[0.0, 0.0], model=model)
    np.testing.assert_array_equal(values[:, 0], values[:, 1])


def test_rotation_translation_permutation_and_supercell_leave_elf_unchanged(model):
    numbers = [25, 46, 8]
    cell = np.array([[3.4, 0.0, 0.0], [0.6, 3.9, 0.0], [0.3, -0.5, 9.5]])
    positions = np.array([[0.1, 0.2, 0.3], [1.9, 2.0, 1.4], [1.0, 3.1, 2.6]])
    moments = [3.2, 0.4, -0.1]
    points = points_in(cell, seed=1)
    reference, _ = wisp.predict_points(structure(numbers, positions, cell), points, moments=moments, model=model)

    rotation, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    rotation[:, 0] *= -np.sign(np.linalg.det(rotation))            # determinant -1: includes a reflection
    shift = np.array([0.37, -1.2, 2.1])
    order = [2, 0, 1]
    moved = structure([numbers[i] for i in order], (positions[order] + shift) @ rotation.T, cell @ rotation.T)
    values, _ = wisp.predict_points(moved, (points + shift) @ rotation.T,
                                    moments=[moments[i] for i in order], model=model)
    np.testing.assert_allclose(values, reference, atol=1e-4)

    doubled = structure(numbers * 2, np.concatenate((positions, positions + cell[0])), cell * [[2], [1], [1]])
    values, _ = wisp.predict_points(doubled, points, moments=moments * 2, model=model)
    np.testing.assert_allclose(values, reference, atol=1e-4)


def test_result_does_not_depend_on_the_edge_cap(model):
    s = mnpd()
    points = points_in(s.cell.numpy(), count=300)
    default, _ = wisp.predict_points(s, points, moments=MNPD_MOMENTS, model=model)
    for cap in (1, 5_000):           # a cap below one point's edges still runs, one point per pass
        capped, _ = wisp.predict_points(s, points[:40] if cap == 1 else points, moments=MNPD_MOMENTS,
                                        model=model, max_edges=cap)
        np.testing.assert_allclose(capped, default[:len(capped)], atol=2e-6)


# Structure input

POSCAR_DIRECT = """variant
1.0
3.4 0.0 0.0
0.6 3.9 0.0
0.3 -0.5 9.5
Mn O
1 2
Direct
0.10 0.20 0.30
0.50 0.50 0.25
0.75 0.10 0.90
"""


def test_poscar_variants_give_the_same_structure(tmp_path):
    cell = np.array([[3.4, 0.0, 0.0], [0.6, 3.9, 0.0], [0.3, -0.5, 9.5]])
    fractional = np.array([[0.10, 0.20, 0.30], [0.50, 0.50, 0.25], [0.75, 0.10, 0.90]])
    cartesian = fractional @ cell

    def rows(array, extra=""):
        return "\n".join(" ".join(f"{x:.12f}" for x in row) + extra for row in array)

    volume = abs(np.linalg.det(cell))
    variants = {
        "direct": POSCAR_DIRECT,
        "cartesian": f"v\n1.0\n{rows(cell)}\nMn O\n1 2\nCartesian\n{rows(cartesian)}\n",
        "scaled": f"v\n2.0\n{rows(cell / 2)}\nMn O\n1 2\nCartesian\n{rows(cartesian / 2)}\n",
        "volume": f"v\n-{volume:.12f}\n{rows(cell / 3)}\nMn O\n1 2\nDirect\n{rows(fractional)}\n",
        "selective": f"v\n1.0\n{rows(cell)}\nMn O\n1 2\nSelective dynamics\nDirect\n{rows(fractional, ' T T F')}\n",
        "velocities": POSCAR_DIRECT + "\n" + rows(np.zeros((3, 3))) + "\n",
        "potcar_names": POSCAR_DIRECT.replace("Mn O\n", "Mn_pv O_s\n"),
        "potcar_hashes": POSCAR_DIRECT.replace("Mn O\n", "Mn_pv/f474ac0d O/79d9987ad87\n"),
        "uppercase": POSCAR_DIRECT.replace("Mn O\n", "MN O\n"),
    }
    for name, text in variants.items():
        path = tmp_path / f"POSCAR_{name}"
        path.write_text(text)
        s = wisp.read_structure(path)
        assert s.numbers.tolist() == [25, 8, 8], name
        np.testing.assert_allclose(s.cell.numpy(), cell, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(s.positions.numpy(), cartesian, atol=1e-9, err_msg=name)
    # The format is recognized from the content, whatever the file is called, and a comment
    # line in another encoding does not matter.
    for name, data in (("Mn0.5O", POSCAR_DIRECT.encode()), ("structure.backup", POSCAR_DIRECT.encode()),
                       ("POSCAR_latin1", POSCAR_DIRECT.replace("variant", "a = 3.4 \u00c5").encode("latin-1"))):
        path = tmp_path / name
        path.write_bytes(data)
        s = wisp.read_structure(path)
        assert s.numbers.tolist() == [25, 8, 8], name
        np.testing.assert_allclose(s.cell.numpy(), cell, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(s.positions.numpy(), cartesian, atol=1e-9, err_msg=name)


def test_poscar_without_symbols_and_non_structures_are_rejected(tmp_path):
    vasp4 = POSCAR_DIRECT.replace("Mn O\n", "")
    (tmp_path / "POSCAR").write_text(vasp4)
    with pytest.raises(ValueError, match="element symbols"):
        wisp.read_structure(tmp_path / "POSCAR")
    for name, content in (("POSCAR_empty", ""), ("POSCAR_text", "not a structure\nat all\n"),
                          ("POSCAR_short", POSCAR_DIRECT.rsplit("\n", 2)[0] + "\n"),
                          ("notes.md", "# Notes\n\nSome text.\n\nMore text\nand more\nand more.\n")):
        (tmp_path / name).write_text(content)
        with pytest.raises(ValueError):
            wisp.read_structure(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        wisp.read_structure(tmp_path / "POSCAR_missing")


SMALL_CELL = """small cell with the automatic grid 24 x 28 x 30
1.0
2.6 0.0 0.0
0.0 3.1 0.0
0.0 0.0 3.5
Mn O
1 1
Direct
0.0 0.0 0.0
0.5 0.5 0.5
"""


def test_elfcar_roundtrip_and_grid_order(tmp_path, model):
    (tmp_path / "POSCAR").write_text(SMALL_CELL)
    result = wisp.predict(tmp_path / "POSCAR", moments=[2.0, 0.0], model=model)
    assert result.up.shape == (24, 28, 30)
    wisp.write_elfcar(tmp_path / "both.ELFCAR", result, spin_polarized=True)
    wisp.write_elfcar(tmp_path / "average.ELFCAR", result)
    s, values = wisp.read_elfcar(tmp_path / "both.ELFCAR")
    assert values.shape == (24, 28, 30, 2)                           # up, then down
    np.testing.assert_array_equal(values[..., 0], result.up)
    np.testing.assert_array_equal(values[..., 1], result.down)
    assert s.numbers.tolist() == [25, 8]
    np.testing.assert_allclose(s.positions.numpy(), result.structure.positions.numpy(), atol=1e-12)
    _, average = wisp.read_elfcar(tmp_path / "average.ELFCAR")
    assert average.shape == (24, 28, 30, 1)
    np.testing.assert_allclose(average[..., 0], result.average, atol=1e-7)
    # VASP stores x fastest: value number nx + 1 in the file is grid point (0, 1, 0).
    numbers = (tmp_path / "average.ELFCAR").read_text().split("\n24 28 30\n")[1].split()
    assert float(numbers[24]) == pytest.approx(float(result.average[0, 1, 0]), abs=1e-7)
    # Grid point (i, j, k) lies at the fractional coordinates (i/nx, j/ny, k/nz).
    point = (np.array([1, 2, 3]) / np.array([24, 28, 30])) @ result.structure.cell.numpy()
    at_point, _ = wisp.predict_points(result.structure, point[None], moments=[2.0, 0.0], model=model)
    assert at_point[0, 0] == pytest.approx(float(result.up[1, 2, 3]), abs=1e-5)


def test_volumetric_input_keeps_its_own_grid(tmp_path, model):
    # A CHGCAR or ELFCAR of a calculation with other settings has another grid than the automatic one.
    (tmp_path / "CHGCAR").write_text(SMALL_CELL + "\n    6    5    4\n 0.1 0.2 0.3\n")
    result = wisp.predict(tmp_path / "CHGCAR", moments=[2.0, 0.0], model=model)
    assert result.up.shape == (6, 5, 4)
    assert wisp.vasp_grid(result.structure) == (24, 28, 30)


def test_ase_atoms():
    reference = mnpd()
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms("MnPd", positions=reference.positions.numpy(), cell=reference.cell.numpy(), pbc=True)
    converted = wisp.as_structure(atoms)
    assert converted.numbers.tolist() == [25, 46]
    np.testing.assert_allclose(converted.cell.numpy(), reference.cell.numpy())
    np.testing.assert_allclose(converted.positions.numpy(), reference.positions.numpy())
    with pytest.raises(ValueError, match="periodic"):
        wisp.as_structure(ase.Atoms("MnPd", positions=reference.positions.numpy()))
    slab = ase.Atoms("MnPd", positions=reference.positions.numpy(), cell=reference.cell.numpy(),
                     pbc=[True, True, False])
    with pytest.raises(ValueError, match="vacuum"):
        wisp.as_structure(slab)


def test_pymatgen_structure():
    reference = mnpd()
    pymatgen = pytest.importorskip("pymatgen.core")
    crystal = pymatgen.Structure(reference.cell.numpy(), ["Mn", "Pd"], reference.positions.numpy(),
                                 coords_are_cartesian=True)
    converted = wisp.as_structure(crystal)
    assert converted.numbers.tolist() == [25, 46]
    np.testing.assert_allclose(converted.positions.numpy(), reference.positions.numpy(), atol=1e-12)


# Grid

# Lengths of cell vectors (angstrom) and the number of grid points along them in the ELFCAR of
# DFT calculations of the dataset (VASP, ENCUT = 680 eV, PREC = Accurate).
DFT_GRIDS = [(2.5595, 24), (2.856, 24), (3.0489, 28), (3.1101, 28), (3.3472, 28), (3.5209, 30), (3.5697, 30),
             (3.9527, 36), (4.2539, 36), (4.4074, 40), (4.7257, 40), (4.9537, 42), (5.2994, 48), (5.9019, 50),
             (6.1794, 54), (9.2103, 80), (9.5139, 84), (9.7337, 84), (34.1327, 294)]


def test_automatic_grid_is_the_grid_of_the_dft_calculations():
    for length, points in DFT_GRIDS:
        cubic = structure([13], [[0.0, 0.0, 0.0]], length * np.eye(3))
        assert wisp.vasp_grid(cubic) == (points, points, points), length
    cell = np.diag([2.856, 5.9019, 34.1327])                         # each axis on its own
    assert wisp.vasp_grid(structure([13], [[0.0, 0.0, 0.0]], cell)) == (24, 50, 294)
    assert wisp.vasp_grid(structure([1], [[0.0, 0.0, 0.0]], 0.05 * np.eye(3))) == (2, 2, 2)


# Command line and output

def run(*arguments) -> int:
    return main([str(a) for a in arguments])


def test_no_other_grid_can_be_requested(tmp_path, model, capsys):
    poscar = EXAMPLES / "POSCAR_MnPd"
    for option in (("--grid", 4, 4, 4), ("--spacing", 0.5)):
        with pytest.raises(SystemExit):
            run("predict", poscar, "-o", tmp_path / "other.ELFCAR", *option)
    assert not (tmp_path / "other.ELFCAR").exists()
    capsys.readouterr()
    for keyword in ({"grid": (4, 4, 4)}, {"spacing": 0.5}):
        with pytest.raises(TypeError):
            wisp.predict(poscar, model=model, **keyword)


def test_cli_writes_average_and_both_channels(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    poscar = EXAMPLES / "POSCAR_MnPd"
    assert run("predict", poscar) == 0                                         # default output name
    out = capsys.readouterr().out
    assert "wisp.ELFCAR" in out and "28 x 28 x 28" in out                      # the automatic grid
    assert "predicted" in out and "Mn" in out and "Pd" in out                  # the moments used are shown
    _, average = wisp.read_elfcar(tmp_path / "wisp.ELFCAR")
    assert average.shape == (28, 28, 28, 1)
    assert run("predict", poscar, "--magmom", "3.951 0.312", "--spin-polarized",
               "-o", tmp_path / "MnPd.ELFCAR") == 0
    _, both = wisp.read_elfcar(tmp_path / "MnPd.ELFCAR")
    assert both.shape == (28, 28, 28, 2) and np.abs(both[..., 0] - both[..., 1]).max() > 0.01


def test_cli_does_not_overwrite(tmp_path, capsys):
    poscar = tmp_path / "POSCAR"
    poscar.write_text((EXAMPLES / "POSCAR_MnPd").read_text())
    target = tmp_path / "ELFCAR"
    target.write_text("results of a DFT run\n")
    assert run("predict", poscar, "-o", target) == 2
    assert target.read_text() == "results of a DFT run\n"
    assert "exists" in capsys.readouterr().err
    assert run("predict", poscar, "-o", poscar, "--overwrite") == 2            # never onto the input
    assert poscar.read_text().startswith("MnPd")
    assert run("predict", poscar, "-o", target, "--overwrite") == 0
    assert wisp.read_elfcar(target)[1].shape == (28, 28, 28, 1)


def test_cli_reports_user_errors_in_one_line(tmp_path, capsys):
    poscar = EXAMPLES / "POSCAR_MnPd"
    (tmp_path / "POSCAR").write_text("not a structure\n")
    cases = [
        ("predict", tmp_path / "POSCAR"),
        ("predict", tmp_path / "missing"),
        ("predict", poscar, "--magmom", "3*1.0", "-o", tmp_path / "a.ELFCAR"),
        ("predict", poscar, "--magmom", "high low", "-o", tmp_path / "a.ELFCAR"),
        ("predict", poscar, "--checkpoint", tmp_path / "POSCAR", "-o", tmp_path / "a.ELFCAR"),
        ("predict", poscar, "--magmom", "100 0", "-o", tmp_path / "a.ELFCAR"),
        ("predict", poscar, "--device", "gpu", "-o", tmp_path / "a.ELFCAR"),
        ("predict", poscar, "-o", tmp_path / "POSCAR" / "a.ELFCAR"),            # not a directory
    ]
    for arguments in cases:
        assert run(*arguments) == 2
        error = capsys.readouterr().err
        assert error.startswith("wisp: error: ") and "Traceback" not in error and error.count("\n") == 1
    assert not (tmp_path / "a.ELFCAR").exists()
    assert run("predict", poscar, "--magmom", "3*1.0", "-o", tmp_path / "a.ELFCAR") == 2
    assert "3 moments for 2 atoms" in capsys.readouterr().err


def test_moments_follow_the_atom_order_of_the_input(tmp_path, model):
    text = """order
1.0
3.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 3.0
Fe O Fe
1 2 1
Direct
0.0 0.0 0.0
0.5 0.5 0.0
0.5 0.0 0.5
0.5 0.5 0.5
"""
    (tmp_path / "POSCAR").write_text(text)
    s = wisp.read_structure(tmp_path / "POSCAR")
    assert s.numbers.tolist() == [26, 8, 8, 26]
    assert wisp.parse_magmom("2.5 2*0 -2.5", 4) == [2.5, 0.0, 0.0, -2.5]
    result = wisp.predict(s, moments="2.5 2*0 -2.5", model=model)
    wisp.write_elfcar(tmp_path / "out.ELFCAR", result, spin_polarized=True)
    written, values = wisp.read_elfcar(tmp_path / "out.ELFCAR")
    assert written.numbers.tolist() == [26, 26, 8, 8]                 # the file groups atoms by element
    np.testing.assert_allclose(written.positions.numpy(), s.positions.numpy()[[0, 3, 1, 2]], atol=1e-12)
    np.testing.assert_array_equal(values[..., 0], result.up)          # the field itself is unchanged
    # The same crystal in the atom order of the file, with the moments reordered in the same way.
    points = points_in(s.cell.numpy(), count=32)
    original, _ = wisp.predict_points(s, points, moments=[2.5, 0.0, 0.0, -2.5], model=model)
    regrouped, _ = wisp.predict_points(written, points, moments=[2.5, -2.5, 0.0, 0.0], model=model)
    np.testing.assert_allclose(regrouped, original, atol=1e-5)
    assert np.abs(original[:, 0] - original[:, 1]).max() > 0.01       # the two Fe moments do differ


def test_output_permissions_follow_the_umask(tmp_path, model):
    result = wisp.predict(mnpd(), moments=[0.0, 0.0], model=model)
    previous = os.umask(0o022)
    try:
        wisp.write_elfcar(tmp_path / "a.ELFCAR", result)
    finally:
        os.umask(previous)
    assert (tmp_path / "a.ELFCAR").stat().st_mode & 0o777 == 0o644
    with pytest.raises(FileExistsError):
        wisp.write_elfcar(tmp_path / "a.ELFCAR", result)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.ELFCAR"]           # no temporary file left


def test_both_channels_from_predicted_moments_carry_a_warning(tmp_path, model):
    predicted = wisp.predict(mnpd(), model=model)
    with pytest.warns(UserWarning, match="predicted"):
        wisp.write_elfcar(tmp_path / "both.ELFCAR", predicted, spin_polarized=True)
    assert "moments predicted" in (tmp_path / "both.ELFCAR").read_text().splitlines()[0]
    given = wisp.predict(mnpd(), moments=MNPD_MOMENTS, model=model)
    wisp.write_elfcar(tmp_path / "given.ELFCAR", given, spin_polarized=True)
    assert "moments given" in (tmp_path / "given.ELFCAR").read_text().splitlines()[0]


# Warnings

def test_rare_and_absent_elements_warn(model):
    cell = 4.0 * np.eye(3)
    with pytest.warns(UserWarning, match="Rn.*not in the training data"):
        wisp.predict_points(structure([86], [[0.0, 0.0, 0.0]], cell), [[1.0, 1.0, 1.0]], model=model)
    with pytest.warns(UserWarning, match="Ne.*1 training structure"):
        wisp.predict_points(structure([10, 8], [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], cell), [[1.0, 1.0, 1.0]],
                            model=model)


def test_overlapping_atoms_warn(model):
    s = structure([26, 26], [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], 3.0 * np.eye(3))
    with pytest.warns(UserWarning, match="0.05"):
        wisp.predict_points(s, [[1.0, 1.0, 1.0]], model=model)


def test_ordinary_run_prints_no_warnings(tmp_path):
    done = subprocess.run([sys.executable, "-m", "wisp", "predict", str(EXAMPLES / "POSCAR_MnPd"),
                           "-o", str(tmp_path / "quiet.ELFCAR")],
                          capture_output=True, text=True)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    # A reader that stops after the first line, as in `wisp predict ... | head -1`, causes no error message.
    process = subprocess.Popen([sys.executable, "-m", "wisp", "predict", str(EXAMPLES / "POSCAR_MnPd"),
                                "-o", str(tmp_path / "piped.ELFCAR")],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    first = process.stdout.readline()
    process.stdout.close()
    errors = process.stderr.read()
    process.wait()
    assert first.startswith("MnPd") and errors == "", errors
    assert (tmp_path / "piped.ELFCAR").exists()
