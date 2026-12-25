"""Molecule tags assigned at attach: grouping, numbering, and cost.

The updater groups particles into molecules through the static (non-reactive) bonds of the
initial configuration; with selfAvoidFlag, two sites of one molecule never bond. Molecules
are numbered in order of their smallest particle tag, and a reactive bond already present
does not join two molecules.

Run where HOOMD and the plugin are installed:
    pytest test_molecule_tags.py -v
"""

import time

import numpy as np
import pytest

hoomd = pytest.importorskip("hoomd")
pytest.importorskip("hoomd.dybond")
from hoomd.dybond import DyBondUpdater

from test_hoomd_plugin import _make_sim

REACTIVE, STATIC = 0, 1  # bond typeids: "A-B" is the reaction's bond type, "S" is static


def _attached_mol_tags(positions, typeids, bonds, box_L):
    """Attach a CPU DyBondUpdater for A-B on a frozen system and return its molecule tags.

    positions (array (N, 3)), typeids (list): particles, types A (0) and B (1).
    bonds (list): initial bonds as (bond typeid, (tag, tag)).
    """
    sim, cell, thermo, n, dt = _make_sim(
        np.asarray(positions, float), typeids, ["A", "B"], ["A-B", "S"], box_L, seed=5,
        frozen=True, device=hoomd.device.CPU, static_bonds=bonds)
    harm = next(f for f in sim.operations.integrator.forces
                if isinstance(f, hoomd.md.bond.Harmonic))
    updater = DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["A", "B"] = dict(bond=harm, bond_typename="A-B", rmin=0.5, rmax=1.3,
                             selfAvoidFlag=True, metropolisFlag=False, kon=1.0, koff=1.0)
    sim.operations.updaters.append(updater)
    sim.run(0)
    return np.asarray(updater._cpp_obj.getMolTags())


def _reference_mol_tags(n, static_pairs):
    """Molecule tags by union-find over static_pairs, numbered by smallest member tag."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in static_pairs:
        parent[find(a)] = find(b)
    number, tags = {}, []
    for t in range(n):
        tags.append(number.setdefault(find(t), len(number)))
    return np.array(tags)


def _grid(n, spacing=1.0):
    """n points on a cubic grid (no two closer than spacing) and the box that holds them."""
    side = int(np.ceil(n ** (1 / 3)))
    idx = np.stack(np.unravel_index(np.arange(n), (side, side, side)), axis=1)
    box_L = side * spacing + 4.0
    return (idx - (side - 1) / 2) * spacing, box_L


def test_molecules_follow_static_bonds_and_are_numbered_by_smallest_tag():
    """Known answer: a chain, a ring, a pair, a three-chain and a lone particle.

    Static bonds come in scrambled order so molecules merge from both ends; the reactive
    bond 1-4 already present must not join {1} to {4, 10}.
    {0, 3, 11} -> 0, {1} -> 1, {2, 5, 9} -> 2, {4, 10} -> 3, {6, 7, 8} -> 4.
    """
    pos, box_L = _grid(12, spacing=1.5)
    typeids = [0] * 12
    typeids[4] = 1
    bonds = [(STATIC, (5, 9)), (STATIC, (7, 8)), (STATIC, (9, 2)), (STATIC, (11, 3)),
             (REACTIVE, (1, 4)), (STATIC, (8, 6)), (STATIC, (2, 5)), (STATIC, (10, 4)),
             (STATIC, (3, 0))]
    tags = _attached_mol_tags(pos, typeids, bonds, box_L)
    np.testing.assert_array_equal(tags, [0, 1, 2, 0, 3, 2, 4, 4, 4, 2, 3, 0])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_molecule_tags_match_union_find_reference_on_random_topologies(seed):
    """Random forests with extra cycle-closing bonds, in random order, against a reference.

    Tags must be identical, not only the same partition: findBondsToMake compares them.
    """
    rng = np.random.default_rng(seed)
    n = 1500
    pos, box_L = _grid(n, spacing=1.5)
    perm = rng.permutation(n)
    tree = [(int(perm[i]), int(perm[rng.integers(0, i)])) for i in range(1, n)
            if rng.random() < 0.9]
    cycles = [tuple(int(x) for x in rng.choice(n, 2, replace=False)) for _ in range(100)]
    static = tree + cycles
    order = rng.permutation(len(static))
    bonds = [(STATIC, static[k]) for k in order]
    typeids = list(rng.integers(0, 2, n))
    tags = _attached_mol_tags(pos, typeids, bonds, box_L)
    np.testing.assert_array_equal(tags, _reference_mol_tags(n, static))


def test_attach_time_is_near_linear_in_system_size():
    """Grouping 200000 particles in 2000 chains of 100 takes seconds, not hours.

    A per-bond linear search over all molecules makes attach quadratic in system size; the
    bound leaves an order of magnitude over a linear-time grouping on a laptop CPU.
    """
    n, chain = 200_000, 100
    pos, box_L = _grid(n)
    static = [(i, i + 1) for i in range(n - 1) if (i + 1) % chain]
    bonds = [(STATIC, p) for p in static]
    typeids = [i % 2 for i in range(n)]
    t0 = time.perf_counter()
    tags = _attached_mol_tags(pos, typeids, bonds, box_L)
    elapsed = time.perf_counter() - t0
    np.testing.assert_array_equal(tags, np.arange(n) // chain)
    assert elapsed < 60, f"attach took {elapsed:.0f} s for {n} particles"
