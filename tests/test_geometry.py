"""Neighbor lists are checked against independent explicit image enumeration."""

from itertools import product

import numpy as np
import pytest
import torch

from wisp.geometry import AtomicStructure, build_atom_graph, build_query_graph, edge_vectors


def structure(positions, cell=None, pbc=(True, True, True)):
    positions = torch.tensor(positions, dtype=torch.float64).reshape(-1, 3)
    return AtomicStructure(
        torch.ones(len(positions), dtype=torch.long), positions,
        torch.eye(3, dtype=torch.float64) if cell is None else torch.tensor(cell, dtype=torch.float64),
        torch.tensor(pbc, dtype=torch.bool),
    )


def edge_set(edges):
    return {(int(s), int(t), tuple(v)) for s, t, v in
            zip(edges.source.tolist(), edges.target.tolist(), edges.shifts.tolist())}


def brute_force(atoms, queries, cutoff, images=8, exclude_self=False):
    """Small-test oracle: enumerate a deliberately oversized image cube."""
    ranges = [range(-images, images + 1) if p else (0,) for p in atoms.pbc.tolist()]
    result = set()
    for shift in product(*ranges):
        offsets = np.asarray(shift) @ atoms.cell.numpy()
        for i, atom in enumerate(atoms.positions.numpy()):
            for j, query in enumerate(queries.numpy()):
                if exclude_self and i == j and shift == (0, 0, 0):
                    continue
                if np.linalg.norm(atom + offsets - query) <= cutoff:
                    result.add((i, j, shift))
    return result


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True), (False, False, False)])
def test_triclinic_neighbors_match_explicit_images(pbc):
    atoms = structure([[0.13, 0.2, 0.3], [0.81, 0.12, 0.45]],
                      [[1.2, 0, 0], [0.95, 0.6, 0], [0.31, 0.2, 0.9]], pbc)
    queries = torch.tensor([[0.4, 0.4, 0.4], [-0.2, 0.1, 0.2], [2.1, -0.3, 0.7]], dtype=torch.float64)
    assert edge_set(build_query_graph(atoms, queries, 0.85)) == brute_force(atoms, queries, 0.85)
    assert edge_set(build_atom_graph(atoms, 0.85)) == brute_force(atoms, atoms.positions, 0.85, exclude_self=True)


def test_skew_cell_requires_images_beyond_adjacent_cells():
    atoms = structure([[0, 0, 0]], [[1, 0, 0], [3.1, 0.2, 0], [0, 0, 2]])
    edges = build_atom_graph(atoms, 0.55)
    assert edge_set(edges) == brute_force(atoms, atoms.positions, 0.55, images=12, exclude_self=True)
    assert bool((edges.shifts.abs() > 1).any())


def test_small_cell_retains_multiple_images_and_periodic_self_images():
    atoms = structure([[0, 0, 0]])
    edges = build_atom_graph(atoms, 1.01)
    assert edges.num_edges == 6
    assert torch.allclose(edge_vectors(atoms, atoms.positions, edges).norm(dim=-1), torch.ones(6, dtype=torch.float64))
    query_edges = build_query_graph(atoms, atoms.positions, 1.01)
    assert query_edges.num_edges == 7
    assert len(edge_set(query_edges)) == 7


def test_atoms_and_queries_can_be_independently_far_unwrapped():
    atoms = structure([[0.13, 0.2, 0.3], [0.81, 0.12, 0.45]],
                      [[1.2, 0, 0], [0.95, 0.6, 0], [0.31, 0.2, 0.9]])
    queries = torch.tensor([[0.4, 0.4, 0.4], [-0.2, 0.1, 0.2]], dtype=torch.float64)
    expected = edge_set(build_query_graph(atoms, queries, 0.85))
    atom_offset = torch.tensor([[107, -61, 25], [-70, 39, 84]], dtype=torch.long)
    query_offset = torch.tensor([[-91, 45, 102], [40, -83, -19]], dtype=torch.long)
    shifted = AtomicStructure(atoms.numbers, atoms.positions + atom_offset.double() @ atoms.cell, atoms.cell, atoms.pbc)
    shifted_queries = queries + query_offset.double() @ atoms.cell
    edges = build_query_graph(shifted, shifted_queries, 0.85)
    restored = {(s, t, tuple(np.asarray(v) + atom_offset[s].numpy() - query_offset[t].numpy()))
                for s, t, v in edge_set(edges)}
    assert restored == expected
    assert torch.all(edge_vectors(shifted, shifted_queries, edges).norm(dim=-1) <= 0.85 + 1e-12)
    shifted_atom_edges = build_atom_graph(shifted, 0.85)
    atom_restored = {(s, t, tuple(np.asarray(v) + atom_offset[s].numpy() - atom_offset[t].numpy()))
                     for s, t, v in edge_set(shifted_atom_edges)}
    assert atom_restored == edge_set(build_atom_graph(atoms, 0.85))


def test_translation_rotation_and_query_chunking_preserve_neighbors():
    atoms = structure([[0.11, 0.23, 0.31], [0.77, 0.13, 0.46]])
    queries = torch.tensor([[0.4, 0.4, 0.4], [-0.2, 0.1, 0.2], [1.8, 0.1, 0.4]], dtype=torch.float64)
    edges = build_query_graph(atoms, queries, 0.63)
    rotation, _ = torch.linalg.qr(torch.tensor([[0.3, 0.7, 0.4], [0.2, 0.1, 0.8], [0.9, 0.3, 0.2]], dtype=torch.float64))
    translation = torch.tensor([7.25, -3.67, 0.35], dtype=torch.float64)
    moved = AtomicStructure(atoms.numbers, atoms.positions @ rotation + translation, atoms.cell @ rotation, atoms.pbc)
    moved_queries = queries @ rotation + translation
    moved_edges = build_query_graph(moved, moved_queries, 0.63)
    assert edge_set(moved_edges) == edge_set(edges)
    torch.testing.assert_close(edge_vectors(moved, moved_queries, moved_edges), edge_vectors(atoms, queries, edges) @ rotation)
    chunked = set()
    for i in range(len(queries)):
        for s, _, shift in edge_set(build_query_graph(atoms, queries[i:i + 1], 0.63)):
            chunked.add((s, i, shift))
    assert chunked == edge_set(edges)


def test_nonperiodic_never_wraps_and_keeps_distinct_coincident_atoms():
    atoms = structure([[0, 0, 0], [0, 0, 0], [0.9, 0, 0]], pbc=(False, False, False))
    edges = build_atom_graph(atoms, 0.2)
    assert edge_set(edges) == {(0, 1, (0, 0, 0)), (1, 0, (0, 0, 0))}
    queries = torch.tensor([[1.05, 0, 0]], dtype=torch.float64)
    assert edge_set(build_query_graph(atoms, queries, 0.2)) == {(2, 0, (0, 0, 0))}


def test_empty_graphs_have_consistent_shapes():
    atoms = structure([[0, 0, 0]], pbc=(False, False, False))
    far_query = torch.tensor([[10, 10, 10]], dtype=torch.float64)
    for edges in (build_atom_graph(atoms, 0.1), build_query_graph(atoms, far_query, 0.1),
                  build_query_graph(atoms, torch.empty((0, 3), dtype=torch.float64), 0.1),
                  build_query_graph(structure([]), far_query, 0.1)):
        assert edges.source.shape == edges.target.shape == (0,)
        assert edges.shifts.shape == (0, 3)
        assert edges.shifts.dtype == torch.long
        assert edge_vectors(atoms, far_query, edges).shape == (0, 3)


def test_vectors_preserve_position_query_and_cell_gradients():
    atoms = structure([[0.9, 0.2, 0.3]])
    atoms.positions.requires_grad_()
    atoms.cell.requires_grad_()
    queries = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64, requires_grad=True)
    edges = build_query_graph(atoms, queries, 0.3)
    assert edge_set(edges) == {(0, 0, (-1, 0, 0))}
    loss = edge_vectors(atoms, queries, edges).square().sum()
    loss.backward()
    torch.testing.assert_close(atoms.positions.grad, torch.tensor([[-0.4, 0, 0]], dtype=torch.float64))
    torch.testing.assert_close(queries.grad, torch.tensor([[0.4, 0, 0]], dtype=torch.float64))
    torch.testing.assert_close(atoms.cell.grad, torch.tensor([[0.4, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.float64))


def test_structure_validation_and_dtype_conversion():
    atoms = structure([[0, 0, 0]])
    converted = atoms.to(dtype=torch.float32)
    assert converted.positions.dtype == converted.cell.dtype == torch.float32
    assert converted.numbers.dtype == torch.long
    assert converted.pbc.dtype == torch.bool
    with pytest.raises(ValueError, match="nonsingular"):
        structure([[0, 0, 0]], cell=[[0, 0, 0]] * 3)
    with pytest.raises(ValueError, match="Atomic numbers"):
        AtomicStructure(torch.tensor([0]), atoms.positions, atoms.cell, atoms.pbc)
    with pytest.raises(ValueError, match="finite"):
        structure([[float("nan"), 0, 0]])
    with pytest.raises(ValueError, match="cutoff"):
        build_atom_graph(atoms, 0)
    with pytest.raises(ValueError, match="dtype and device"):
        build_query_graph(atoms, atoms.positions.float(), 1)
