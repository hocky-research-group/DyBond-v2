"""Integration tests for the compiled DyBond HOOMD plugin.

These require a working HOOMD build with the ``hoomd.dybond`` plugin installed
(see ``Lab_notebook.md`` for the container build recipe). They are skipped
automatically where HOOMD is not importable, so the pure-Python reference tests
in ``test_dybond_reference.py`` can still run in a plain environment.

Run inside the HOOMD container:
    pytest test_hoomd_plugin.py -v
"""

import itertools

import numpy as np
import pytest

hoomd = pytest.importorskip("hoomd")
dyb = pytest.importorskip("hoomd.dybond")
from hoomd.dybond import DyBond as GPU_DyBond, DyBondUpdater as GPU_DyBondUpdater

class DyBond(hoomd.operation.Updater):
    def __init__(self, trigger: hoomd.trigger.Trigger, nlist, thermo, force_cpu=False):
        super().__init__(trigger)
        self.nlist = nlist
        self.thermo = thermo
        self.force_cpu = force_cpu
        self._param_sets = []
        self._updater = GPU_DyBondUpdater(trigger, nlist, thermo)

    def set_params(self, bond_type, A, B, nondybonds, r0,
                   rmin, rmax, kspring, flag_temperature, flag_force,
                   flag_metropolis, Tmelt, alpha, kon_init, kon_melt,
                   koff_init, koff_melt, checksteps, dt, particle_clusterids,
                   self_avoiding, userseed):
        self._param_sets.append({
            'bond_type': bond_type, 'A': A, 'B': B, 'r0': r0,
            'rmin': rmin, 'rmax': rmax, 'flag_temperature': flag_temperature,
            'flag_force': flag_force, 'flag_metropolis': flag_metropolis,
            'Tmelt': Tmelt, 'alpha': alpha, 'kon_init': kon_init,
            'kon_melt': kon_melt, 'koff_init': koff_init, 'koff_melt': koff_melt,
            'self_avoiding': self_avoiding, 'kspring': kspring, 'userseed': userseed,
            'dt': dt
        })

    def _attach_hook(self):
        self._updater._simulation = self._simulation
        self._updater.nlist._attach(self._simulation)
        self._updater.thermo._attach(self._simulation)

        bond_force = None
        for force in self._simulation.operations.integrator.forces:
            if isinstance(force, hoomd.md.bond.Bond):
                bond_force = force
                break
        if bond_force is None:
            bond_force = hoomd.md.bond.Harmonic()
            bond_force.params[self._param_sets[0]['bond_type']] = dict(k=200.0, r0=1.0)
            self._simulation.operations.integrator.forces.append(bond_force)

        for p in self._param_sets:
            sim_dt = self._simulation.operations.integrator.dt
            dt_ratio = p['dt'] / sim_dt if sim_dt > 0 else 1.0
            
            spec = GPU_DyBond(
                name=p['bond_type'],
                bond=bond_force,
                kon=p['kon_init'] * dt_ratio,
                koff=p['koff_init'] * dt_ratio,
                rmin=p['rmin'],
                rmax=p['rmax'],
                nameA=p['A'],
                nameB=p['B'],
                metropolisFlag=bool(p['flag_metropolis']),
                forceFlag=bool(p['flag_force']),
                selfAvoidFlag=bool(p['self_avoiding'])
            )
            if p['flag_force']:
                spec.setForceParams(p['flag_force'])
            if p['flag_temperature']:
                spec.setTemperatureParams(p['Tmelt'], p['alpha'], p['kon_melt'] * dt_ratio, p['koff_melt'] * dt_ratio)
            
            self._updater.append(spec)

        self._updater._attach_hook()
        self._cpp_obj = self._updater._cpp_obj

    def get_bonds_made(self, bond_type):
        for db in self._updater.dybonds:
            if db.name == bond_type:
                return db.bonds
        return 0

    def get_num_dynamic_bonds(self):
        return sum(db.bonds for db in self._updater.dybonds)

def _get_device():
    try:
        return hoomd.device.GPU()
    except Exception:
        return hoomd.device.CPU()


def _available_devices():
    """Every device the host can actually build, as (id, factory) pairs.

    Tests parameterized over this run once per device, so a CPU/GPU divergence in
    the bonding kernels fails the suite on any host that has both.
    """
    devices = [("cpu", hoomd.device.CPU)]
    try:
        hoomd.device.GPU()
    except Exception:
        return devices
    return devices + [("gpu", hoomd.device.GPU)]


def _make_sim(positions, typeids, types, bond_types, box_L, kT=0.1, seed=1,
              sorter_period=None, frozen=False, static_bonds=None, device=None,
              bond_force=None):
    """Build a Simulation. If ``frozen`` is True no integration method is added,
    so particles never move -- useful for holding an exact contact geometry while
    only the dynamic-bond kinetics evolve.

    ``static_bonds`` is a list of ``(bond_typeid, (tag_i, tag_j))`` placed in the
    initial snapshot. The updater traces these at startup to assign molecule tags,
    so they are what makes two reactive sites belong to the same molecule.
    ``device`` overrides the autodetected device. ``bond_force`` replaces the
    default harmonic bond potential, so a test can drive DyBond with FENE or
    Tether bonds instead; its params must already be set for every bond type.
    """
    n = len(positions)
    snap = hoomd.Snapshot()
    snap.particles.N = n
    snap.particles.types = list(types)
    snap.particles.typeid[:] = np.asarray(typeids, dtype=int)
    snap.particles.position[:] = positions
    if frozen:
        mass = 1e20
        snap.particles.mass[:] = mass
        rng = np.random.default_rng(seed)
        snap.particles.velocity[:] = rng.normal(0.0, np.sqrt(kT / mass), size=(n, 3))
    else:
        snap.particles.mass[:] = 1.0
    snap.configuration.box = [box_L, box_L, box_L, 0, 0, 0]
    snap.bonds.types = list(bond_types)
    if static_bonds:
        snap.bonds.N = len(static_bonds)
        snap.bonds.typeid[:] = np.asarray([bt for bt, _ in static_bonds], dtype=int)
        snap.bonds.group[:] = np.asarray([pair for _, pair in static_bonds], dtype=int)

    sim = hoomd.Simulation(device=_get_device() if device is None else device(),
                           seed=seed)
    sim.create_state_from_snapshot(snap)

    sim.operations.tuners.clear()
    if sorter_period is not None:
        sim.operations.tuners.append(
            hoomd.tune.ParticleSorter(trigger=hoomd.trigger.Periodic(sorter_period)))

    dt = 0.001
    integ = hoomd.md.Integrator(dt=dt)
    cell = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    wca = hoomd.md.pair.LJ(nlist=cell, mode="shift")
    for a, b in itertools.combinations_with_replacement(types, 2):
        wca.params[(a, b)] = dict(epsilon=1.0, sigma=1.0)
        wca.r_cut[(a, b)] = 2.0 ** (1.0 / 6.0)
    integ.forces.append(wca)
    if bond_force is None:
        bond_force = hoomd.md.bond.Harmonic()
        for bt in bond_types:
            bond_force.params[bt] = dict(k=200.0, r0=1.0)
    integ.forces.append(bond_force)
    integ.methods.append(
        hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=kT))
    sim.operations.integrator = integ
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    return sim, cell, thermo, n, dt


def _max_valence(sim, n):
    g = np.asarray(sim.state.get_snapshot().bonds.group)
    if len(g) == 0:
        return 0, 0
    counts = np.bincount(g.reshape(-1), minlength=n)
    return len(g), int(counts.max())


def test_small_dimers_form_with_valence_one():
    """Two isolated pairs -> exactly two bonds, valence 1."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0], [4.0, 0, 0], [5.0, 0, 0]])
    sim, cell, thermo, n, dt = _make_sim(pos, [0, 0, 0, 0], ["P"], ["P-P"], 20.0)
    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="P-P", A="P", B="P", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=200.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=1, Tmelt=1.6, alpha=200.0,
                      kon_init=40.0, kon_melt=0.0, koff_init=0.001, koff_melt=0.0,
                      checksteps=cs, dt=dt, particle_clusterids="0 1 2 3",
                      self_avoiding=0, userseed=7)
    sim.operations.updaters.append(bonder)
    worst = 0
    for _ in range(20):
        sim.run(5)
        nb, mv = _max_valence(sim, n)
        worst = max(worst, mv)
    nb, _ = _max_valence(sim, n)
    assert nb == 2
    assert worst == 1


def test_valence_stays_one_under_particle_sorting():
    """Regression for the getNthTag bug: with a frequent ParticleSorter (so bond
    storage index != tag-set position and tag != index), valence must never
    exceed 1."""
    npair = 32
    pos = []
    for k in range(npair):
        x = k * 2.5
        pos.append([x, 0, 0]); pos.append([x + 1.0, 0, 0])
    pos = np.array(pos, float)
    pos[:, 0] -= pos[:, 0].mean()
    n = len(pos)
    L = npair * 2.5 + 5
    sim, cell, thermo, n, dt = _make_sim(pos, [0] * n, ["P"], ["P-P"], L,
                                         kT=0.5, sorter_period=3)
    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="P-P", A="P", B="P", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=200.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=1, Tmelt=1.6, alpha=200.0,
                      kon_init=40.0, kon_melt=0.0, koff_init=0.05, koff_melt=0.0,
                      checksteps=cs, dt=dt,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=7)
    sim.operations.updaters.append(bonder)
    worst = 0
    for _ in range(40):
        sim.run(25)
        _, mv = _max_valence(sim, n)
        worst = max(worst, mv)
    assert worst == 1


def test_dense_mixture_forms_dimers():
    """A dense P gas self-assembles into dimers (majority paired, valence 1)."""
    n_side, spacing = 5, 1.25
    coords = np.array(list(itertools.product(range(n_side), repeat=3)), float)
    L = n_side * spacing
    coords = (coords + 0.5) * spacing - L / 2
    n = len(coords)
    sim, cell, thermo, n, dt = _make_sim(coords, [0] * n, ["P"], ["P-P"], L,
                                         kT=1.0, seed=3)
    sim.operations.integrator.methods[0].gamma.default = 1.0
    cs = 5  # P_on = kon * dt * cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="P-P", A="P", B="P", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.4, kspring=200.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=1, Tmelt=1.6, alpha=200.0,
                      kon_init=40.0, kon_melt=0.0, koff_init=0.2, koff_melt=0.0,
                      checksteps=cs, dt=0.005,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=7)
    sim.operations.updaters.append(bonder)
    worst = 0
    for _ in range(12):
        sim.run(1000)
        nb, mv = _max_valence(sim, n)
        worst = max(worst, mv)
    nb, _ = _max_valence(sim, n)
    assert worst == 1
    assert 2 * nb / n > 0.4  # a substantial fraction paired into dimers


def test_two_bond_types_coexist_valence_one():
    """A-B and A-C dynamic bond types on one updater both populate; no A binder
    is ever bonded twice; get_bonds_made matches the snapshot."""
    n_side, spacing = 5, 1.3
    coords = np.array(list(itertools.product(range(n_side), repeat=3)), float)
    L = n_side * spacing
    coords = (coords + 0.5) * spacing - L / 2
    n = len(coords)
    typeids = [i % 3 for i in range(n)]
    sim, cell, thermo, n, dt = _make_sim(coords, typeids, ["A", "B", "C"],
                                         ["A-B", "A-C"], L, kT=1.0, seed=5)
    sim.operations.integrator.methods[0].gamma.default = 1.0
    cs = 5  # P_on = kon * dt * cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    common = dict(nondybonds=0, r0=1.0, rmin=0.8, rmax=1.4, kspring=200.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=1,
                  Tmelt=1.6, alpha=200.0, kon_melt=0.0, koff_melt=0.0,
                  checksteps=cs, dt=0.005,
                  particle_clusterids=" ".join(str(i) for i in range(n)),
                  self_avoiding=0, userseed=7)
    bonder.set_params(bond_type="A-B", A="A", B="B", kon_init=40.0,
                      koff_init=0.5, **common)
    bonder.set_params(bond_type="A-C", A="A", B="C", kon_init=40.0,
                      koff_init=0.5, **common)
    sim.operations.updaters.append(bonder)

    worst = 0
    n_ab = n_ac = 0
    for _ in range(12):
        sim.run(1000)
        _, mv = _max_valence(sim, n)
        worst = max(worst, mv)
        snap = sim.state.get_snapshot()
        tid = np.asarray(snap.bonds.typeid)
        n_ab = int((tid == 0).sum())
        n_ac = int((tid == 1).sum())
    assert worst == 1
    assert n_ab > 0 and n_ac > 0
    # updater's per-type counter agrees with the actual bond table
    assert bonder.get_bonds_made("A-B") == n_ab
    assert bonder.get_bonds_made("A-C") == n_ac
    assert bonder.get_num_dynamic_bonds() == n_ab + n_ac


def test_ABCD_competition_matches_ideal_ratio():
    """Compiled-plugin version of the A/B/C/D competition.

    Each unit holds one A, one D, one B and one C at the exact rest length
    (A and D each 1.0 from both B and C). Four dynamic bond types A-B, A-C, D-B,
    D-C compete for the shared B and C binders. Particles are frozen so the
    contact geometry is fixed and the equilibrium is the ideal detailed-balance
    result: P(bond present) from the 6-state partition function

        Z = 1 + K_AB + K_AC + K_DB + K_DC + K_AB*K_DC + K_AC*K_DB,
        P(A-B) = K_AB (1 + K_DC)/Z, etc.,   K_XY = kon_XY/koff_XY.

    The measured populations must match these to within a few percent, and no
    binder is ever in two bonds.
    """
    Aid, Bid, Cid, Did = 0, 1, 2, 3
    xA = np.sqrt(1.0 - 0.7 ** 2)
    local = {Aid: [-xA, 0.7, 0.0], Did: [xA, 0.7, 0.0],
             Bid: [0.0, 0.0, 0.0], Cid: [0.0, 1.4, 0.0]}
    n_units, dx = 40, 12.0
    pos, typeids = [], []
    for u in range(n_units):
        for t in (Aid, Did, Bid, Cid):
            p = list(local[t]); p[0] += u * dx
            pos.append(p); typeids.append(t)
    pos = np.array(pos)
    pos[:, 0] -= pos[:, 0].mean()  # center the units in the box
    L = n_units * dx + 10.0

    sim, cell, thermo, n, dt = _make_sim(
        pos, typeids, ["A", "B", "C", "D"], ["A-B", "A-C", "D-B", "D-C"],
        L, seed=17, frozen=True)

    koff = 0.05
    K = {"A-B": 3.0, "A-C": 0.5, "D-B": 1.5, "D-C": 2.0}
    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    common = dict(nondybonds=0, r0=1.0, rmin=0.5, rmax=1.3, kspring=100.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=0,  # exact contact
                  Tmelt=1.6, alpha=200.0, kon_melt=0.0, koff_melt=0.0,
                  checksteps=cs, dt=1.0,
                  particle_clusterids=" ".join(str(i) for i in range(n)),
                  self_avoiding=0, userseed=7)
    bonder.set_params(bond_type="A-B", A="A", B="B", kon_init=K["A-B"] * koff,
                      koff_init=koff, **common)
    bonder.set_params(bond_type="A-C", A="A", B="C", kon_init=K["A-C"] * koff,
                      koff_init=koff, **common)
    bonder.set_params(bond_type="D-B", A="D", B="B", kon_init=K["D-B"] * koff,
                      koff_init=koff, **common)
    bonder.set_params(bond_type="D-C", A="D", B="C", kon_init=K["D-C"] * koff,
                      koff_init=koff, **common)
    sim.operations.updaters.append(bonder)

    kab, kac, kdb, kdc = K["A-B"], K["A-C"], K["D-B"], K["D-C"]
    Z = 1 + kab + kac + kdb + kdc + kab * kdc + kac * kdb
    ideal = [kab * (1 + kdc) / Z, kac * (1 + kdb) / Z,
             kdb * (1 + kac) / Z, kdc * (1 + kab) / Z]

    sim.run(20000)  # burn in
    names = ["A-B", "A-C", "D-B", "D-C"]
    acc = np.zeros(4)
    n_samples, interval = 6000, 10
    worst = 0
    for i in range(n_samples):
        sim.run(interval)
        for ti, nm in enumerate(names):
            acc[ti] += bonder.get_bonds_made(nm)
        if i % 500 == 0:
            _, mv = _max_valence(sim, n)
            worst = max(worst, mv)
    measured = acc / n_samples / n_units

    assert worst == 1
    # With the per-type just-unbound exclusion there is no ordering bias, so the
    # frozen occupancies match the ideal partition function tightly.
    for ti in range(4):
        assert abs(measured[ti] - ideal[ti]) < 0.02, (names[ti], measured[ti], ideal[ti])
    # A's B:C preference and D's C:B preference follow the ideal ratios
    assert abs((measured[0] / measured[1]) / (ideal[0] / ideal[1]) - 1) < 0.12
    assert abs((measured[3] / measured[2]) / (ideal[3] / ideal[2]) - 1) < 0.12


#: Unit vectors placing m partners at the rest length around one site, with every
#: partner-partner distance above rmax so partners never compete as a pair.
_STAR_DIRECTIONS = {
    1: [[1.0, 0.0, 0.0]],
    2: [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    3: [[1.0, 0.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0, 0.0],
        [-0.5, -np.sqrt(3.0) / 2.0, 0.0]],
    4: (np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        / np.sqrt(3.0)).tolist(),
}


@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("m", sorted(_STAR_DIRECTIONS))
def test_single_reaction_star_matches_pair_partition_function(device_id, device, m):
    """One A site with m free B partners, all in range of a single A-B reaction.

    Each A-B pair inside [rmin, rmax] is a two-state system with equilibrium
    constant K, and A carries at most one bond, so the frozen star has the
    partition function

        Z = 1 + m K,    P(A bound) = m K / (1 + m K).

    Unlike the A/B/C/D test, the competing partners here belong to the same
    reaction, so the result depends on how one reaction's sweep treats several
    candidates for one site, not only on how separate reactions share sites.
    m = 1 is the single-pair control.
    """
    Aid, Bid = 0, 1
    # Units on a compact 4x4x4 lattice: a line of units would need a box, and so a
    # cell list, hundreds of sigma on a side. Spacing 6 keeps sites of different
    # units at least 4 apart, beyond rmax.
    n_side, dx, n_units = 4, 6.0, 40
    L = n_side * dx
    pos, typeids = [], []
    for u in range(n_units):
        ix, iy, iz = u % n_side, (u // n_side) % n_side, u // n_side ** 2
        origin = (np.array([ix, iy, iz]) + 0.5) * dx - L / 2.0
        pos.append(origin); typeids.append(Aid)
        for d in _STAR_DIRECTIONS[m]:
            pos.append(origin + np.asarray(d)); typeids.append(Bid)
    pos = np.array(pos)

    sim, cell, thermo, n, dt = _make_sim(
        pos, typeids, ["A", "B"], ["A-B"], L, seed=29, frozen=True,
        device=device)

    # Per-sweep probabilities of 0.01 keep the discrete-time correction, of order
    # m * P_on relative, well inside the tolerance.
    K, koff, cs = 1.0, 0.01, 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.5, rmax=1.3, kspring=100.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0,  # exact contact
                      Tmelt=1.6, alpha=200.0, kon_init=K * koff, kon_melt=0.0,
                      koff_init=koff, koff_melt=0.0, checksteps=cs, dt=1.0,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=11)
    sim.operations.updaters.append(bonder)

    sim.run(5000)  # burn in: relaxation takes ~1/((m+1) P_on) <= 50 sweeps
    n_samples, interval = 8000, 10
    total, worst = 0, 0
    for i in range(n_samples):
        sim.run(interval)
        total += bonder.get_bonds_made("A-B")
        if i % 500 == 0:
            _, mv = _max_valence(sim, n)
            worst = max(worst, mv)
    measured = total / n_samples / n_units
    ideal = m * K / (1.0 + m * K)

    assert worst == 1, f"[{device_id}] a site carried more than one dynamic bond"
    assert abs(measured - ideal) < 0.02, (
        f"[{device_id}] m = {m}: P(A bound) = {measured:.4f}, "
        f"pair partition function gives {ideal:.4f}")


def _mean_bonds_per_unit(device, unit, unit_types, p, seed):
    """Long-run mean dynamic-bond count of frozen copies of one unit.

    Args:
        device (type): hoomd device class to run on.
        unit (list[list[float]]): site positions of one unit, inside a cube of
            side 4 so copies on a spacing-6 lattice stay out of range.
        unit_types (list[int]): type id of each site, 0 for A and 1 for B.
        p (float): per-sweep formation and breaking probability (K = 1).
        seed (int): simulation and reaction seed.

    Returns:
        float: bonds per unit, averaged over samples and units.
    """
    n_side, dx = 4, 6.0
    L = n_side * dx
    origins = (np.array(list(itertools.product(range(n_side), repeat=3)), float)
               + 0.5) * dx - L / 2
    pos = (origins[:, None, :] + np.asarray(unit, float)[None, :, :]).reshape(-1, 3)
    sim, cell, thermo, n, dt = _make_sim(
        pos, list(unit_types) * len(origins), ["A", "B"], ["A-B"], L, seed=seed,
        frozen=True, device=device)
    bonder = DyBond(hoomd.trigger.Periodic(1), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.5, rmax=1.3, kspring=100.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      kon_init=p, kon_melt=0.0, koff_init=p, koff_melt=0.0,
                      checksteps=1, dt=1.0,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=seed)
    sim.operations.updaters.append(bonder)
    sim.run(200)
    n_samples, total = 3000, 0
    for _ in range(n_samples):
        sim.run(2)
        total += bonder.get_bonds_made("A-B")
    assert _max_valence(sim, n)[1] <= 1, "a site carried more than one dynamic bond"
    return total / n_samples / len(origins)


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_large_step_star_matches_pair_partition_function(device_id, device):
    """The star keeps P(A bound) = mK/(1 + mK) at a large per-sweep probability.

    With P_on = P_off = 0.3 and m = 4, resolving all of a reaction's makes before
    its breaks gives P_bound/P_free = (1 - (1 - P_on)^m)/P_off, so P(A bound) =
    0.717. A single pass over every candidate pair, bonded or free, in random
    order is reversible at any step and gives the partition-function value 0.8.
    """
    unit = [[0.0, 0.0, 0.0]] + _STAR_DIRECTIONS[4]
    measured = _mean_bonds_per_unit(device, unit, [0, 1, 1, 1, 1], 0.3, seed=47)
    assert abs(measured - 0.8) < 0.02, (
        f"[{device_id}] P(A bound) = {measured:.4f}, partition function gives 0.8")


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_large_step_square_matches_monomer_dimer_distribution(device_id, device):
    """A ring of four candidate pairs samples its matchings with equal weight.

    With K = 1 the square's matchings (empty, four single bonds, two pairs of
    opposite bonds) are equally likely, so the mean bond count is 8/7. Its
    candidate graph has a cycle, which a sweep that resolves simultaneous makes
    cannot balance: at P_on = P_off = 0.3 that gives 1.093.
    """
    unit = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    measured = _mean_bonds_per_unit(device, unit, [0, 1, 0, 1], 0.3, seed=53)
    assert abs(measured - 8.0 / 7.0) < 0.02, (
        f"[{device_id}] bonds per square = {measured:.4f}, "
        f"monomer-dimer distribution gives {8.0 / 7.0:.4f}")


#: Octahedral directions; neighbouring partners sit sqrt(2) apart, beyond rmax.
_OCTAHEDRON = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]


@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("m_b,m_c", [(1, 1), (2, 1), (2, 3)])
def test_two_reactions_star_matches_pair_partition_function(device_id, device, m_b, m_c):
    """One A site with m_b B partners and m_c C partners, under separate A-B and
    A-C reactions with different equilibrium constants.

    Every pair in range is a two-state system and A carries at most one bond, so

        Z = 1 + m_b K_B + m_c K_C,
        P(A-B) = m_b K_B / Z,    P(A-C) = m_c K_C / Z.

    This combines both kinds of competition: several partners within one
    reaction, and several reactions drawing on the same site.
    """
    Aid, Bid, Cid = 0, 1, 2
    n_side, dx, n_units = 4, 6.0, 40
    L = n_side * dx
    pos, typeids = [], []
    for u in range(n_units):
        ix, iy, iz = u % n_side, (u // n_side) % n_side, u // n_side ** 2
        origin = (np.array([ix, iy, iz]) + 0.5) * dx - L / 2.0
        pos.append(origin); typeids.append(Aid)
        for k, d in enumerate(_OCTAHEDRON[:m_b + m_c]):
            pos.append(origin + np.asarray(d, float))
            typeids.append(Bid if k < m_b else Cid)
    pos = np.array(pos)

    sim, cell, thermo, n, dt = _make_sim(
        pos, typeids, ["A", "B", "C"], ["A-B", "A-C"], L, seed=41, frozen=True,
        device=device)

    koff, cs = 0.01, 1
    K = {"A-B": 1.0, "A-C": 2.0}
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    common = dict(nondybonds=0, r0=1.0, rmin=0.5, rmax=1.3, kspring=100.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=0,
                  Tmelt=1.6, alpha=200.0, kon_melt=0.0, koff_melt=0.0,
                  checksteps=cs, dt=1.0,
                  particle_clusterids=" ".join(str(i) for i in range(n)),
                  self_avoiding=0, userseed=19)
    bonder.set_params(bond_type="A-B", A="A", B="B", kon_init=K["A-B"] * koff,
                      koff_init=koff, **common)
    bonder.set_params(bond_type="A-C", A="A", B="C", kon_init=K["A-C"] * koff,
                      koff_init=koff, **common)
    sim.operations.updaters.append(bonder)

    sim.run(5000)
    n_samples, interval = 8000, 10
    acc = {"A-B": 0, "A-C": 0}
    worst = 0
    for i in range(n_samples):
        sim.run(interval)
        for name in acc:
            acc[name] += bonder.get_bonds_made(name)
        if i % 500 == 0:
            _, mv = _max_valence(sim, n)
            worst = max(worst, mv)
    Z = 1.0 + m_b * K["A-B"] + m_c * K["A-C"]
    ideal = {"A-B": m_b * K["A-B"] / Z, "A-C": m_c * K["A-C"] / Z}

    assert worst == 1, f"[{device_id}] a site carried more than one dynamic bond"
    for name in acc:
        measured = acc[name] / n_samples / n_units
        assert abs(measured - ideal[name]) < 0.02, (
            f"[{device_id}] (m_b, m_c) = ({m_b}, {m_c}): P({name}) = {measured:.4f}, "
            f"pair partition function gives {ideal[name]:.4f}")


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_bonds_break_only_inside_the_reaction_window(device_id, device):
    """A bond can break only where the same pair could have formed it.

    Formation requires rmin < r < rmax. Breaking a bond outside that window would
    remove bonded configurations that no forward move can restore, so the bonded
    and unbonded populations would no longer be related by the per-pair
    equilibrium constant. Three frozen bonded pairs sit beyond rmax, inside the
    window, and below rmin; with no re-formation and a large P_off only the pair
    inside the window may break.
    """
    seps = {"beyond_rmax": 1.5, "inside": 1.0, "below_rmin": 0.6}
    pos, pairs = [], {}
    for k, (name, r) in enumerate(seps.items()):
        x0 = -6.0 + 6.0 * k
        pairs[name] = frozenset((len(pos), len(pos) + 1))
        pos += [[x0, 0.0, 0.0], [x0 + r, 0.0, 0.0]]
    pos = np.array(pos)
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1] * len(seps), ["A", "B"], ["A-B"], 24.0, seed=31,
        frozen=True, device=device,
        static_bonds=[(0, tuple(p)) for p in pairs.values()])

    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=100.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      kon_init=0.0, kon_melt=0.0, koff_init=0.2, koff_melt=0.0,
                      checksteps=cs, dt=1.0,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=13)
    sim.operations.updaters.append(bonder)
    sim.run(200)  # survival of a breakable pair: 0.8**200

    groups = np.asarray(sim.state.get_snapshot().bonds.group)
    present = {frozenset(map(int, g)) for g in groups}
    assert pairs["inside"] not in present, f"[{device_id}] in-window bond never broke"
    assert pairs["beyond_rmax"] in present, f"[{device_id}] bond beyond rmax broke"
    assert pairs["below_rmin"] in present, f"[{device_id}] bond below rmin broke"


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_accepted_pairs_form_a_maximal_matching(device_id, device):
    """No accepted pair is dropped while both of its sites remain free.

    Each square has alternating A and B corners, so its four sides are four
    candidate pairs and its diagonals are out of reach. With P_on = 1 every side
    is accepted in the first sweep. Resolving the accepted sides in priority
    order bonds the first side, discards the two sides it touches, and then
    bonds the opposite side, whose sites are still free: every square ends the
    sweep with two bonds, whatever the priorities.
    """
    side, spacing = 4, 4.0
    L = side * spacing
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    origins = (np.array(list(itertools.product(range(side), repeat=3)), float)
               + 0.5) * spacing - L / 2
    pos = (origins[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    n_squares = len(origins)
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1, 0, 1] * n_squares, ["A", "B"], ["A-B"], L, seed=41,
        frozen=True, device=device)
    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.5, rmax=1.3, kspring=100.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      kon_init=1.0, kon_melt=0.0, koff_init=0.0, koff_melt=0.0,
                      checksteps=cs, dt=1.0,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=19)
    sim.operations.updaters.append(bonder)
    sim.run(1)

    groups = np.asarray(sim.state.get_snapshot().bonds.group)
    per_square = np.bincount(groups[:, 0] // 4, minlength=n_squares)
    short = int((per_square < 2).sum())
    assert short == 0, f"[{device_id}] {short} of {n_squares} squares hold one bond"


def _two_updater_sim(second_pair):
    """Two dynamic-bond updaters on one CPU simulation, the first binding A-B.

    Returns the simulation with both updaters appended and not yet attached;
    ``second_pair`` names the types the second updater binds.
    """
    types = ["A", "B", "C", "D"]
    pos = np.array([[-3.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    a, b = second_pair
    bond_types = ["A-B", f"{a}-{b}"]
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1, 2, 3], types, bond_types, 12.0, seed=43, frozen=True,
        device=hoomd.device.CPU)
    common = dict(nondybonds=0, r0=1.0, rmin=0.5, rmax=1.3, kspring=100.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=0, Tmelt=1.6,
                  alpha=200.0, kon_init=0.5, kon_melt=0.0, koff_init=0.1,
                  koff_melt=0.0, checksteps=1, dt=1.0,
                  particle_clusterids=" ".join(str(i) for i in range(n)),
                  self_avoiding=0, userseed=23)
    for bond_type, (x, y) in [("A-B", ("A", "B")), (f"{a}-{b}", (a, b))]:
        bonder = DyBond(hoomd.trigger.Periodic(1), cell, thermo)
        bonder.set_params(bond_type=bond_type, A=x, B=y, **common)
        sim.operations.updaters.append(bonder)
    return sim


def test_updaters_sharing_a_reactive_type_are_refused():
    """Each updater tracks occupancy only for the bonds it makes.

    Two updaters that both bind type A would each see an A site as free while
    the other holds it, so A could carry two dynamic bonds. Attaching the
    second updater must fail and name the shared type.
    """
    sim = _two_updater_sim(("A", "C"))
    with pytest.raises(ValueError, match=r"\['A'\]"):
        sim.run(1)


def test_updaters_on_disjoint_types_run_together():
    """Updaters whose reactive types do not overlap remain a valid setup."""
    sim = _two_updater_sim(("C", "D"))
    sim.run(20)
    assert sim.timestep == 20


@pytest.mark.parametrize("rate", ["kon_init", "koff_init", "kon_melt", "koff_melt"])
def test_per_sweep_probability_above_one_is_refused(rate):
    """A rate whose per-sweep probability exceeds one cannot be sampled.

    P = k * dt * period is used directly as a probability, so a value above one
    saturates at one and the sampled equilibrium constant is no longer
    k_on / k_off. Attaching such a reaction must fail and name the rate; each of
    the four rates (low and high temperature) is checked on its own.
    """
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1], ["A", "B"], ["A-B"], 10.0, seed=59, frozen=True,
        device=hoomd.device.CPU)
    rates = dict(kon_init=0.5, koff_init=0.5, kon_melt=0.5, koff_melt=0.5)
    rates[rate] = 1.2
    bonder = DyBond(hoomd.trigger.Periodic(1), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.5, rmax=1.3, kspring=100.0, flag_temperature=1,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      checksteps=1, dt=1.0, particle_clusterids="0 1",
                      self_avoiding=0, userseed=61, **rates)
    sim.operations.updaters.append(bonder)
    name = {"kon_init": "kon ", "koff_init": "koff ",
            "kon_melt": "kon_melt", "koff_melt": "koff_melt"}[rate]
    with pytest.raises(ValueError, match=name + r".* = 1\.2"):
        sim.run(1)


def _frozen_pair_updater(rates, static_bonds=None, extra=None):
    """A frozen A-B contact and a DyBondUpdater for it, sweeping every step on CPU.

    rates (dict): kon and koff (and optionally kon_melt, koff_melt with a Tmelt)
        merged into the A-B spec. static_bonds (list or None): initial bonds as
        (bond typeid, (tag, tag)), passed to _make_sim; typeid 0 is the dynamic
        A-B type. extra (list or None): further particle positions, typed B.
    Returns (sim, updater).
    """
    pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]] + (extra or [])
    sim, cell, thermo, n, dt = _make_sim(
        np.array(pos), [0, 1] + [1] * len(extra or []), ["A", "B"], ["A-B"], 10.0,
        seed=67, frozen=True, device=hoomd.device.CPU, static_bonds=static_bonds)
    harm = next(f for f in sim.operations.integrator.forces
                if isinstance(f, hoomd.md.bond.Harmonic))
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["A", "B"] = dict(bond=harm, bond_typename="A-B", rmin=0.5, rmax=1.3,
                             selfAvoidFlag=False, metropolisFlag=False, **rates)
    sim.operations.updaters.append(updater)
    return sim, updater


@pytest.mark.parametrize("name,value", [("kon", -1.0), ("koff", -1.0),
                                        ("kon", float("nan")), ("koff", float("nan")),
                                        ("kon_melt", -1.0), ("koff_melt", float("nan")),
                                        ("Tmelt", float("nan")), ("alpha", float("nan"))])
def test_negative_or_non_finite_rate_is_refused(name, value):
    """Rates are probabilities per unit time: negative or NaN values have no meaning.

    Tmelt and alpha set the switch between the two rate sets; a NaN there makes
    every interpolated rate NaN.

    A negative k_on never fires while k_off still breaks bonds, and a NaN compares
    false against every bound, so neither may pass the per-sweep check.
    """
    rates = dict(kon=10.0, koff=10.0, Tmelt=1.0, alpha=200.0, kon_melt=10.0,
                 koff_melt=10.0)
    rates[name] = value
    sim, _ = _frozen_pair_updater(rates)
    with pytest.raises(ValueError, match=name + r" .*(negative|finite)"):
        sim.run(1)


@pytest.mark.parametrize("dt", [float("nan"), float("inf"), 0.0])
def test_invalid_dt_is_refused_at_attach(dt):
    """The per-sweep probabilities are k dt period; dt must be finite and positive.

    A NaN dt makes every comparison false, so every eligible bond would form and none
    break; a zero or negative dt silently stops both directions. (HOOMD itself refuses a
    negative dt when the integrator attaches, so that case is covered between runs.)
    """
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    sim.operations.integrator.dt = dt
    with pytest.raises(ValueError, match=r"dt .*finite and positive"):
        sim.run(1)


@pytest.mark.parametrize("dt", [float("nan"), -0.001, 0.0])
def test_invalid_dt_set_between_runs_is_refused(dt):
    """dt is read at every sweep, so a later invalid value is refused at the next sweep."""
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    sim.run(1)
    sim.operations.integrator.dt = dt
    with pytest.raises(ValueError, match=r"dt .*finite and positive"):
        sim.run(1)


def test_rate_cap_is_rechecked_when_dt_changes():
    """The per-sweep probability uses the integrator's current dt, so the cap must too.

    kon = 500 gives 0.5 per sweep at dt = 0.001 and 2.0 at dt = 0.004.
    """
    sim, _ = _frozen_pair_updater(dict(kon=500.0, koff=1.0))
    sim.run(1)
    sim.operations.integrator.dt = 0.004
    with pytest.raises(ValueError, match=r"kon .* = 2"):
        sim.run(1)


@pytest.mark.parametrize("retry", ["same_updater", "new_updater"])
def test_initial_dynamic_bonds_sharing_a_site_are_refused(retry):
    """Each reactive site carries at most one dynamic bond; a state with two is outside it.

    Site occupancy is a flag per particle, so after one of the two bonds broke the
    site would read as free while still bonded, and could take a third partner.
    The refusal must leave nothing attached or claimed: after the state is fixed,
    the same updater, or a new one on the same types, attaches and runs.
    """
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=0.0),
                                        static_bonds=[(0, (0, 1)), (0, (0, 2))],
                                        extra=[[-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match=r"particle 0 .*2 dynamic bonds"):
        sim.run(1)
    snap = sim.state.get_snapshot()
    snap.bonds.N = 1
    snap.bonds.typeid[:] = [0]
    snap.bonds.group[:] = [[0, 1]]
    sim.state.set_snapshot(snap)
    if retry == "new_updater":
        sim.operations.updaters.remove(updater)
        harm = next(f for f in sim.operations.integrator.forces
                    if isinstance(f, hoomd.md.bond.Harmonic))
        fresh = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), updater.nlist, updater.thermo)
        fresh["A", "B"] = dict(bond=harm, bond_typename="A-B", rmin=0.5, rmax=1.3,
                               selfAvoidFlag=False, metropolisFlag=False,
                               kon=10.0, koff=0.0)
        sim.operations.updaters.append(fresh)
    sim.run(2)
    assert sim.state.get_snapshot().bonds.N == 1


def test_one_initial_dynamic_bond_per_site_is_accepted():
    """A valid starting matching, such as a continuation frame, attaches and runs."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=0.0),
                                        static_bonds=[(0, (0, 1))])
    sim.run(2)
    assert sim.state.get_snapshot().bonds.N == 1


def test_static_bonds_of_a_dynamic_type_between_other_types_are_not_counted():
    """A bond counts as dynamic only if its endpoint types are a reaction's pair.

    The bond type A-B is the A-B reaction's, but C-C bonds of that type are static: the
    updater never makes or breaks them. A C particle holding two of them is valid.
    """
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.0, 4.0, 0.0], [1.0, 4.0, 0.0], [-1.0, 4.0, 0.0]])
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1, 2, 2, 2], ["A", "B", "C"], ["A-B"], 10.0, seed=71, frozen=True,
        device=hoomd.device.CPU, static_bonds=[(0, (2, 3)), (0, (2, 4))])
    harm = next(f for f in sim.operations.integrator.forces
                if isinstance(f, hoomd.md.bond.Harmonic))
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["A", "B"] = dict(bond=harm, bond_typename="A-B", rmin=0.5, rmax=1.3,
                             selfAvoidFlag=False, metropolisFlag=False,
                             kon=10.0, koff=0.0)
    sim.operations.updaters.append(updater)
    sim.run(2)
    groups = {tuple(sorted(int(i) for i in g)) for g in sim.state.get_snapshot().bonds.group}
    assert {(2, 3), (2, 4)} <= groups


def test_reattached_updater_uses_the_bond_parameters_set_while_detached():
    """Removing an updater forgets the parameters it attached with.

    Parameters changed while it is detached are the ones the new C++ object copies, so
    reattaching compares against those and is accepted.
    """
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=0.0))
    sim.run(1)
    sim.operations.updaters.remove(updater)
    harm = next(f for f in sim.operations.integrator.forces
                if isinstance(f, hoomd.md.bond.Harmonic))
    harm.params["A-B"] = dict(k=150.0, r0=1.0)
    sim.operations.updaters.append(updater)
    sim.run(1)
    assert updater._attached


def test_removed_updater_releases_its_neighbor_list_thermo_and_bond_force():
    """The updater attaches its neighbor list, thermo compute and bond force itself, so
    removing it must give each back: once their other users are removed too, they are
    detached and free to join another simulation."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=0.0))
    sim.run(1)
    integ = sim.operations.integrator
    nlist, thermo = updater.nlist, updater.thermo
    harm = next(f for f in integ.forces if isinstance(f, hoomd.md.bond.Harmonic))
    sim.operations.updaters.remove(updater)
    sim.operations.computes.remove(thermo)
    sim.operations.integrator = None
    assert not thermo._attached
    assert not harm._attached
    assert not nlist._attached


def test_failed_attach_after_the_checks_leaves_nothing_held(monkeypatch):
    """A failure while building the C++ updater releases the reactive-type claim and every
    dependency attached so far; the same updater then attaches and runs."""
    import hoomd.dybond.dybond as module
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=0.0))
    thermo = updater.thermo

    def broken(*args, **kwargs):
        raise RuntimeError("simulated C++ construction failure")

    real = module._dybond.DyBondUpdaterGPU
    monkeypatch.setattr(module._dybond, "DyBondUpdaterGPU", broken)
    with pytest.raises(RuntimeError, match="simulated"):
        sim.run(1)
    assert not updater._attached
    assert sim.__dict__.get("_dybond_reactive_types", {}) == {}
    sim.operations.updaters.remove(updater)
    sim.operations.computes.remove(thermo)
    assert not thermo._attached
    monkeypatch.setattr(module._dybond, "DyBondUpdaterGPU", real)
    sim.operations.computes.append(thermo)
    sim.operations.updaters.append(updater)
    sim.run(1)
    assert updater._attached


def _bond_history_on(device, n_checks=20):
    """Dynamic-bond sets over time for a frozen random A/B mixture.

    A and B alternate on a jittered simple cubic lattice of unit spacing, so every
    site has six partners in the window and every sweep exercises the conflict
    resolution between accepted pairs. Returns one frozenset of bonded particle
    pairs per check.
    """
    rng = np.random.default_rng(3)
    side = 6
    L = float(side)
    grid = np.array(list(itertools.product(range(side), repeat=3)))
    pos = grid - L / 2 + 0.5 + rng.uniform(-0.1, 0.1, size=grid.shape)
    typeids = (grid.sum(axis=1) % 2).tolist()
    sim, cell, thermo, n, dt = _make_sim(
        pos, typeids, ["A", "B"], ["A-B"], L, seed=37, frozen=True, device=device)
    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="A-B", A="A", B="B", nondybonds=0, r0=1.0,
                      rmin=0.5, rmax=1.3, kspring=100.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      kon_init=0.3, kon_melt=0.0, koff_init=0.1, koff_melt=0.0,
                      checksteps=cs, dt=1.0,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=0, userseed=17)
    sim.operations.updaters.append(bonder)
    history = []
    for _ in range(n_checks):
        sim.run(5)
        groups = np.asarray(sim.state.get_snapshot().bonds.group)
        history.append(frozenset(frozenset(map(int, g)) for g in groups))
    return history


def test_equivalent_simulations_reproduce_the_same_bond_history():
    """The bonding history is a function of the seed and the configuration alone.

    Two identical simulations built one after the other in the same process must
    form and break the same bonds: nothing about how many reactions were created
    earlier may enter the random streams.
    """
    cpu = dict(_available_devices())["cpu"]
    first, second = _bond_history_on(cpu), _bond_history_on(cpu)
    assert any(len(s) > 0 for s in first), "no bonds formed: the test exercises nothing"
    for k, (a, b) in enumerate(zip(first, second)):
        assert a == b, f"check {k}: bond sets differ by {len(a ^ b)} pairs"


def test_cpu_and_gpu_form_and_break_the_same_bonds():
    """With per-pair trials the sweep is a pure function of the configuration.

    Every random decision is keyed by the time step and the sorted pair of tags,
    and conflicts are resolved by pair priorities drawn the same way, so the CPU
    and GPU paths must produce identical bond sets, sweep after sweep.
    """
    devices = dict(_available_devices())
    if "gpu" not in devices:
        pytest.skip("needs both a CPU and a GPU device")
    cpu, gpu = _bond_history_on(devices["cpu"]), _bond_history_on(devices["gpu"])
    assert any(len(s) > 0 for s in cpu), "no bonds formed: the test exercises nothing"
    for k, (a, b) in enumerate(zip(cpu, gpu)):
        assert a == b, f"check {k}: CPU and GPU bond sets differ by {len(a ^ b)} pairs"


def test_ABCD_dynamic_competition_rearranges():
    """Moving A/B/C/D soup at low epsilon: bonds form, break and swap partners
    constantly. This is the dynamic counterpart of the frozen test -- here the
    particles diffuse, so the closest-partner rule and the Metropolis distance
    factor are both live and partners genuinely compete geometrically.

    At low binding affinity (epsilon = ln(kon/koff) ~ 0-1) with a fast off-rate,
    bonds turn over many times over the run. We check the bookkeeping survives
    heavy rearrangement (valence never exceeds 1 -- the invariant the getNthTag
    bug used to break), that all four bond types stay populated, that partners
    actually swap (many more distinct bonded pairs than are ever present at
    once), and that the competition still favors the higher-rate partner
    (A prefers B, D prefers C), tracking the kon/koff ratio."""
    n_side, spacing = 6, 1.25
    coords = np.array(list(itertools.product(range(n_side), repeat=3)), float)
    L = n_side * spacing
    coords = (coords + 0.5) * spacing - L / 2
    n = len(coords)
    typeids = [i % 4 for i in range(n)]  # equimolar A,B,C,D
    sim, cell, thermo, n, dt = _make_sim(coords, typeids, ["A", "B", "C", "D"],
                                         ["A-B", "A-C", "D-B", "D-C"], L,
                                         kT=1.0, seed=23)
    sim.operations.integrator.methods[0].gamma.default = 1.0
    cs = 20
    # low epsilon (Keq ~ 1-3) with a fast off-rate -> frequent rearrangement
    koff = 2.0                      # Poff = koff*cs*dt = 0.2  -> bond life ~5 checks
    Keq = {"A-B": 3.0, "A-C": 1.0, "D-B": 1.0, "D-C": 3.0}
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    common = dict(nondybonds=0, r0=1.0, rmin=0.8, rmax=1.4, kspring=200.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=1,
                  Tmelt=1.6, alpha=200.0, kon_melt=0.0, koff_melt=0.0,
                  checksteps=cs, dt=0.005,
                  particle_clusterids=" ".join(str(i) for i in range(n)),
                  self_avoiding=0, userseed=7)
    for name, (a, b) in {"A-B": ("A", "B"), "A-C": ("A", "C"),
                         "D-B": ("D", "B"), "D-C": ("D", "C")}.items():
        bonder.set_params(bond_type=name, A=a, B=b,
                          kon_init=Keq[name] * koff, koff_init=koff, **common)
    sim.operations.updaters.append(bonder)

    sim.run(5000)  # burn in
    names = ["A-B", "A-C", "D-B", "D-C"]
    totals = np.zeros(4)
    worst_valence = 0
    peak_simultaneous = 0
    seen_pairs = set()
    n_samples, interval = 150, 100
    for _ in range(n_samples):
        sim.run(interval)
        snap = sim.state.get_snapshot()
        g = np.asarray(snap.bonds.group)
        tid = np.asarray(snap.bonds.typeid)
        for ti in range(4):
            totals[ti] += int((tid == ti).sum())
        if len(g):
            counts = np.bincount(g.reshape(-1), minlength=n)
            worst_valence = max(worst_valence, int(counts.max()))
            peak_simultaneous = max(peak_simultaneous, len(g))
            for pair in g:
                seen_pairs.add((int(min(pair)), int(max(pair))))

    # 1) correctness invariant survives heavy turnover
    assert worst_valence == 1
    # 2) all four bond types stay populated
    assert all(totals[ti] > 0 for ti in range(4)), totals
    # 3) genuine rearrangement: far more distinct pairs than ever coexist
    assert peak_simultaneous > 10
    assert len(seen_pairs) > 3 * peak_simultaneous, (len(seen_pairs), peak_simultaneous)
    # 4) competition still favors the higher-rate partner (A->B, D->C)
    n_ab, n_ac, n_db, n_dc = totals
    assert n_ab > n_ac and n_dc > n_db, totals
    assert (n_ab / n_ac) > 1.5 and (n_dc / n_db) > 1.5, totals


def _harmonic(*bond_types):
    """A harmonic bond force with r0 = 1 for each named bond type."""
    harm = hoomd.md.bond.Harmonic()
    for bt in bond_types:
        harm.params[bt] = dict(k=200.0, r0=1.0)
    return harm


def _reaction(bond, name, A, B, koff=1.0):
    return GPU_DyBond(name=name, bond=bond, kon=1.0, koff=koff, rmin=0.8, rmax=1.3,
                      nameA=A, nameB=B, selfAvoidFlag=False)


@pytest.mark.parametrize("second", [("A", "B"), ("B", "A")])
def test_append_refuses_a_second_reaction_on_one_type_pair(second):
    """Each type pair holds one reaction, whichever order its types are named in.

    The sweep releases a site only for the reaction whose bond broke, so a second
    reaction on the same pair could re-form the bond within the sweep that broke it,
    and its sampling is not established. Registering one must fail, naming the pair
    and both bond types, and must leave the first reaction in place."""
    harm = _harmonic("A-B-fast", "A-B-slow")
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1),
                                hoomd.md.nlist.Cell(buffer=0.4),
                                hoomd.md.compute.ThermodynamicQuantities(hoomd.filter.All()))
    fast = _reaction(harm, "A-B-fast", "A", "B")
    updater.append(fast)
    with pytest.raises(ValueError, match=r"'A'.*'B'.*'A-B-fast'.*'A-B-slow'"):
        updater.append(_reaction(harm, "A-B-slow", *second))
    assert updater.dybonds == [fast]


def test_append_of_the_same_reaction_twice_keeps_one():
    """Appending a reaction already registered changes nothing."""
    harm = _harmonic("A-B")
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1),
                                hoomd.md.nlist.Cell(buffer=0.4),
                                hoomd.md.compute.ThermodynamicQuantities(hoomd.filter.All()))
    reaction = _reaction(harm, "A-B", "A", "B")
    updater.append(reaction)
    updater.append(reaction)
    assert updater.dybonds == [reaction]


@pytest.mark.parametrize("key", [("A", "B"), ("B", "A")])
def test_setitem_replaces_the_reaction_on_its_type_pair(key):
    """Assigning a pair again replaces its reaction instead of adding a second."""
    harm = _harmonic("A-B-fast", "A-B-slow")
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1),
                                hoomd.md.nlist.Cell(buffer=0.4),
                                hoomd.md.compute.ThermodynamicQuantities(hoomd.filter.All()))
    common = dict(bond=harm, kon=1.0, rmin=0.8, rmax=1.3, selfAvoidFlag=False)
    updater["A", "B"] = dict(bond_typename="A-B-fast", koff=1.0, **common)
    updater[key] = dict(bond_typename="A-B-slow", koff=0.0, **common)
    assert [(r.name, r.koff) for r in updater.dybonds] == [("A-B-slow", 0.0)]
    assert updater[key].name == "A-B-slow"


def test_setitem_refuses_to_split_a_reaction_over_several_pairs():
    """Assigning one pair of a reaction that covers several pairs is refused.

    Replacing it would drop the reaction from its other pairs, and keeping it would
    leave two reactions on the assigned pair."""
    harm = _harmonic("X", "Y")
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1),
                                hoomd.md.nlist.Cell(buffer=0.4),
                                hoomd.md.compute.ThermodynamicQuantities(hoomd.filter.All()))
    wide = _reaction(harm, "X", "A", "B")
    wide.add_particles("A", "C")
    updater.append(wide)
    with pytest.raises(ValueError, match=r"'A'.*'B'.*'X'.*'Y'"):
        updater["A", "B"] = dict(bond=harm, bond_typename="Y", kon=1.0, koff=1.0,
                                 rmin=0.8, rmax=1.3, selfAvoidFlag=False)
    assert updater.dybonds == [wide]


def _updater():
    return GPU_DyBondUpdater(hoomd.trigger.Periodic(1), hoomd.md.nlist.Cell(buffer=0.4),
                             hoomd.md.compute.ThermodynamicQuantities(hoomd.filter.All()))


def _reaction_params(bond, name, koff=1.0):
    return dict(bond=bond, bond_typename=name, kon=1.0, koff=koff, rmin=0.8, rmax=1.3,
                selfAvoidFlag=False)


def test_reaction_is_found_under_either_type_order():
    """A pair's reaction is retrieved by either order of its types, also after it is
    replaced through the other order."""
    harm = _harmonic("A-B-fast", "A-B-slow")
    updater = _updater()
    updater["A", "B"] = _reaction_params(harm, "A-B-fast")
    assert updater["B", "A"].name == "A-B-fast"
    updater["B", "A"] = _reaction_params(harm, "A-B-slow")
    assert updater["A", "B"].name == "A-B-slow"
    assert updater["B", "A"].name == "A-B-slow"
    assert [r.name for r in updater.dybonds] == ["A-B-slow"]


def test_setitem_refuses_a_reaction_whose_pairs_differ_from_the_key():
    """Assigning a DyBond under a key it does not cover is refused and removes nothing."""
    harm = _harmonic("A-B", "C-D")
    updater = _updater()
    updater["A", "B"] = _reaction_params(harm, "A-B")
    original = updater["A", "B"]
    with pytest.raises(ValueError, match=r"\('A', 'B'\).*\('C', 'D'\)"):
        updater["B", "A"] = _reaction(harm, "C-D", "C", "D")
    assert updater.dybonds == [original]


def test_setitem_replaces_a_reaction_on_a_group_of_pairs_only_whole():
    """A key naming groups of types covers every pair between them: assigning the same
    key replaces that reaction, while assigning one of its pairs is refused."""
    harm = _harmonic("X", "Y", "Z")
    updater = _updater()
    updater[("A", "B"), "C"] = _reaction_params(harm, "X")
    assert sorted(updater[("A", "B"), "C"].names) == [("A", "C"), ("B", "C")]
    updater[("A", "B"), "C"] = _reaction_params(harm, "Y")
    assert [r.name for r in updater.dybonds] == ["Y"]
    with pytest.raises(ValueError, match=r"'A'.*'C'.*'Y'.*'Z'"):
        updater["A", "C"] = _reaction_params(harm, "Z")
    assert [r.name for r in updater.dybonds] == ["Y"]


@pytest.mark.parametrize("how", ["setitem", "append"])
def test_reactions_cannot_change_once_attached(how):
    """The C++ updater holds the reactions built at attach, so changing the Python set
    afterwards would leave the sweep running reactions the checks no longer see."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 1], ["A", "B", "C"],
                                         ["A-B-fast", "A-B-slow"], 20.0, frozen=True)
    harm = sim.operations.integrator.forces[1]
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["A", "B"] = _reaction_params(harm, "A-B-fast")
    sim.operations.updaters.append(updater)
    sim.run(0)
    original = updater.dybonds
    with pytest.raises(RuntimeError, match="attached"):
        if how == "setitem":
            updater["B", "A"] = _reaction_params(harm, "A-B-slow")
        else:
            updater.append(_reaction(harm, "A-B-slow", "A", "C"))
    assert updater.dybonds == original


def test_attach_refuses_a_pair_added_to_a_registered_reaction():
    """A pair added to a reaction after registration is checked again at attach."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 1], ["A", "B"], ["A-B-fast", "A-B-slow"],
                                         20.0, frozen=True)
    harm = sim.operations.integrator.forces[1]
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater.append(_reaction(harm, "A-B-fast", "A", "B"))
    slow = _reaction(harm, "A-B-slow", "A", "A")
    updater.append(slow)
    slow.add_particles("B", "A")
    sim.operations.updaters.append(updater)
    with pytest.raises(ValueError, match=r"'A'.*'B'.*'A-B-fast'.*'A-B-slow'"):
        sim.run(0)


def test_reactions_sharing_a_bond_force_break_only_their_own_bond_type():
    """A reaction breaks bonds of its own bond type only, not every bond on its pair.

    Two reactions on distinct type pairs share one harmonic force: "fast" (A-B,
    k_off dt = 1) and "slow" (C-D, k_off = 0), neither forming bonds. The A-B bond
    of type "fast" must break in the first sweep; an A-B bond of type "slow" is
    static, since no reaction makes slow bonds on A-B, and must survive, as must
    the slow reaction's own C-D bond. The fast bond's breaking shows the sweep ran;
    the particles are frozen, so every bond stays inside the window."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0], [4.0, 0, 0], [5.0, 0, 0],
                    [0, 4.0, 0], [1.0, 4.0, 0]], float)
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0, 1, 0, 1, 2, 3], ["A", "B", "C", "D"], ["fast", "slow"], 20.0,
        seed=11, frozen=True, static_bonds=[(0, (0, 1)), (1, (2, 3)), (1, (4, 5))])

    bonder = DyBond(hoomd.trigger.Periodic(1), cell, thermo)
    common = dict(nondybonds=0, r0=1.0, rmin=0.8, rmax=1.3, kspring=200.0,
                  flag_temperature=0, flag_force=0, flag_metropolis=0,
                  Tmelt=1.6, alpha=200.0, kon_init=0.0, kon_melt=0.0,
                  koff_melt=0.0, checksteps=1, dt=dt,
                  particle_clusterids="0 1 2 3 4 5", self_avoiding=0, userseed=7)
    bonder.set_params(bond_type="fast", A="A", B="B", koff_init=1.0 / dt, **common)
    bonder.set_params(bond_type="slow", A="C", B="D", koff_init=0.0, **common)
    sim.operations.updaters.append(bonder)

    sim.run(2)
    assert sorted(r.name for r in bonder._updater.dybonds) == ["fast", "slow"]
    snap = sim.state.get_snapshot()
    remaining = sorted((tuple(sorted(int(t) for t in g)), int(b))
                       for g, b in zip(snap.bonds.group, snap.bonds.typeid))
    assert remaining == [((2, 3), 1), ((4, 5), 1)]
    assert bonder.get_bonds_made("fast") == 0
    assert bonder.get_bonds_made("slow") == 1


def test_zero_temperature_guards_bind_and_unbind():
    """At T=0 exact-contact binding and stretched slip-bond unbinding should be
    well-defined, not NaN-driven."""
    cs = 1

    # exact-contact binding with Metropolis enabled: factor should reduce to 1
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 0], ["P"], ["P-P"], 20.0, frozen=True)
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="P-P", A="P", B="P", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=200.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=1, Tmelt=1.6, alpha=200.0,
                      kon_init=1000.0, kon_melt=0.0, koff_init=0.0, koff_melt=0.0,
                      checksteps=cs, dt=dt, particle_clusterids="0 1",
                      self_avoiding=0, userseed=7)
    sim.operations.updaters.append(bonder)
    sim.run(2)
    assert bonder.get_num_dynamic_bonds() == 1

    # stretched slip-bond at T=0: off-rate should become effectively certain
    snap = hoomd.Snapshot()
    snap.particles.N = 2
    snap.particles.types = ["P"]
    snap.particles.typeid[:] = np.array([0, 0], dtype=int)
    snap.particles.position[:] = np.array([[0, 0, 0], [1.1, 0, 0]], float)
    mass = 1e20
    snap.particles.mass[:] = mass
    rng = np.random.default_rng(13)
    snap.particles.velocity[:] = rng.normal(0.0, np.sqrt(1.0 / mass), size=(2, 3))
    snap.configuration.box = [20.0, 20.0, 20.0, 0, 0, 0]
    snap.bonds.types = ["P-P"]
    snap.bonds.N = 1
    snap.bonds.group[:] = np.array([[0, 1]], dtype=int)
    snap.bonds.typeid[:] = np.array([0], dtype=int)
    sim = hoomd.Simulation(device=_get_device(), seed=13)
    sim.create_state_from_snapshot(snap)
    integ = hoomd.md.Integrator(dt=dt)
    langevin = hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0)
    integ.methods.append(langevin)
    cell = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    wca = hoomd.md.pair.LJ(nlist=cell, mode="shift")
    wca.params[("P", "P")] = dict(epsilon=1.0, sigma=1.0)
    wca.r_cut[("P", "P")] = 2.0 ** (1.0 / 6.0)
    integ.forces.append(wca)
    harm = hoomd.md.bond.Harmonic()
    harm.params["P-P"] = dict(k=200.0, r0=1.0)
    integ.forces.append(harm)
    sim.operations.integrator = integ
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="P-P", A="P", B="P", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=200.0, flag_temperature=0,
                      flag_force=1.0, flag_metropolis=1, Tmelt=1.6, alpha=200.0,
                      kon_init=0.0, kon_melt=0.0, koff_init=1000.0, koff_melt=0.0,
                      checksteps=cs, dt=dt, particle_clusterids="0 1",
                      self_avoiding=0, userseed=7)
    sim.operations.updaters.append(bonder)
    sim.run(1)
    assert bonder.get_num_dynamic_bonds() == 0


def test_bond_resolution_typename_and_typeid():
    """Test that bond_typename and bond_typeid resolve correctly using the real hoomd package."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 0], ["P"], ["P-P"], 20.0, frozen=True)
    
    # 1. Test using bond_typename directly
    updater1 = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    harm = _integrator_harmonic(sim)
    
    updater1[('P', 'P')] = {
        'bond': harm,
        'bond_typename': 'P-P',
        'kon': 10.0,
        'koff': 0.1,
        'rmin': 0.8,
        'rmax': 1.2,
        'selfAvoidFlag': True,
    }
    spec1 = updater1[('P', 'P')]
    assert spec1.name == 'P-P'

    # 2. Test using bond_typeid with deferred resolution during simulation attachment
    updater2 = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater2[('P', 'P')] = {
        'bond': harm,
        'bond_typeid': 0,
        'kon': 10.0,
        'koff': 0.1,
        'rmin': 0.8,
        'rmax': 1.2,
        'selfAvoidFlag': True,
    }
    spec2 = updater2[('P', 'P')]
    
    # Before simulation run/attachment, the name is the integer index
    assert spec2.name == 0
    
    # Attach updater and run 0 steps to trigger attachment
    sim.operations.updaters.append(updater2)
    sim.run(0)
    
    # After simulation attachment, the name is resolved to the string typename
    assert spec2.name == 'P-P'


# --------------------------------------------------------------------------
# Self-avoidance: same-molecule exclusion must be governed by the flag, and
# must be governed identically on every device.
# --------------------------------------------------------------------------

def _self_avoidance_sim(device, self_avoiding, seed=23):
    """Two reactive R sites tethered into one molecule, plus a free R pair.

    Layout (all distances 1.0, so every candidate sits at the bond rest length):

        R0 --static-- L2 --static-- R1        <- one molecule, R0/R1 in range
        R3           R4                       <- two singleton molecules

    R0 and R1 are 1.0 apart and are therefore eligible partners on distance
    grounds alone; only the molecule test can keep them apart. R3-R4 is the
    control and must bond regardless. Returns (n_intra, n_inter).
    """
    s3 = np.sqrt(3.0) / 2.0
    pos = np.array([
        [0.0, 0.0, 0.0],    # 0  R, molecule A
        [1.0, 0.0, 0.0],    # 1  R, molecule A
        [0.5, s3, 0.0],     # 2  L, molecule A (tether hub)
        [5.0, 0.0, 0.0],    # 3  R, singleton
        [6.0, 0.0, 0.0],    # 4  R, singleton
    ])
    typeids = [0, 0, 1, 0, 0]
    sim, cell, thermo, n, dt = _make_sim(
        pos, typeids, ["R", "L"], ["R-R", "tether"], 24.0,
        seed=seed, frozen=True, device=device,
        static_bonds=[(1, (0, 2)), (1, (2, 1))])

    cs = 1
    bonder = DyBond(hoomd.trigger.Periodic(cs), cell, thermo)
    bonder.set_params(bond_type="R-R", A="R", B="R", nondybonds=0, r0=1.0,
                      rmin=0.8, rmax=1.3, kspring=200.0, flag_temperature=0,
                      flag_force=0, flag_metropolis=0, Tmelt=1.6, alpha=200.0,
                      kon_init=40.0, kon_melt=0.0, koff_init=0.0, koff_melt=0.0,
                      checksteps=cs, dt=dt,
                      particle_clusterids=" ".join(str(i) for i in range(n)),
                      self_avoiding=int(self_avoiding), userseed=7)
    sim.operations.updaters.append(bonder)
    sim.run(400)

    snap = sim.state.get_snapshot()
    groups = np.asarray(snap.bonds.group)
    typeid = np.asarray(snap.bonds.typeid)
    dyn = {frozenset(map(int, g)) for g, t in zip(groups, typeid) if t == 0}
    n_intra = int(frozenset((0, 1)) in dyn)
    n_inter = int(frozenset((3, 4)) in dyn)
    return n_intra, n_inter


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_self_avoidance_blocks_intramolecular_bond(device_id, device):
    """With the flag set, two sites on one molecule must never bond."""
    n_intra, n_inter = _self_avoidance_sim(device, self_avoiding=True)
    assert n_inter == 1, f"[{device_id}] control pair 3-4 failed to bond"
    assert n_intra == 0, (
        f"[{device_id}] sites 0 and 1 share a molecule and bonded anyway")


@pytest.mark.parametrize("device_id,device", _available_devices())
def test_self_avoidance_off_permits_intramolecular_bond(device_id, device):
    """Without the flag, the same two sites are allowed to bond.

    This is the half that the CPU path used to get wrong: it applied the
    molecule test unconditionally, so intramolecular bonding was impossible on
    CPU no matter how the flag was set, while GPU honored it.
    """
    n_intra, n_inter = _self_avoidance_sim(device, self_avoiding=False)
    assert n_inter == 1, f"[{device_id}] control pair 3-4 failed to bond"
    assert n_intra == 1, (
        f"[{device_id}] self_avoiding=False but sites 0 and 1 never bonded")


# --------------------------------------------------------------------------
# The Metropolis acceptance factor must use whichever bond potential the
# integrator uses, not an assumed harmonic form. This is what generalizes the
# scheme of Mitra et al. (Soft Matter 19, 4223, 2023), where only a harmonic
# bond was supported.
# --------------------------------------------------------------------------

BOND_POTENTIALS = {
    # name -> (factory, expected plugin class stem)
    "harmonic": (lambda: _harmonic_force(k=20.0, r0=1.0), "DyBondHarmonic"),
    "fene": (lambda: _fene_force(k=2.0, r0=2.0), "DyBondFENE"),
    "tether": (lambda: _tether_force(), "DyBondTether"),
}



@pytest.mark.parametrize("exclusion", ["1-3", "1-4"])
def test_exclusions_that_follow_dynamic_bonds_are_refused(exclusion):
    """Candidate pairs come from the neighbor list, so its exclusions must not track the bonds.

    A 1-3 or 1-4 exclusion removes a pair whenever a dynamic bond completes the excluded
    path, so the set of pairs a sweep may bond would depend on the current bonds and the
    sampled distribution would no longer be the target. Attaching must fail and name it.
    """
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    updater.nlist.exclusions = [exclusion]
    with pytest.raises(ValueError, match=f"exclusion.*'{exclusion}'"):
        sim.run(1)


@pytest.mark.parametrize("exclusions", [[], ["body"], ["angle", "constraint"]])
def test_exclusions_fixed_by_static_topology_are_accepted(exclusions):
    """Exclusions that dynamic bonds cannot change leave the candidate pairs bond-independent."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    updater.nlist.exclusions = exclusions
    sim.run(2)
    assert sim.timestep == 2


def test_exclusion_added_after_attach_is_refused_at_the_next_sweep():
    """The exclusions can be reassigned after attach, so every sweep checks them."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    sim.run(1)
    updater.nlist.exclusions = ["1-3"]
    with pytest.raises(ValueError, match="exclusion.*'1-3'"):
        sim.run(1)



def _integrator_lj(sim):
    """The LJ pair force in sim's integrator."""
    return next(f for f in sim.operations.integrator.forces if isinstance(f, hoomd.md.pair.LJ))


def test_pair_interaction_that_bonding_switches_off_is_refused():
    """Forming a bond must change the MD energy by exactly the bond energy u(r).

    A bond exclusion on a pair force's neighbor list removes the pair interaction w(r)
    between the two sites once they bond, so the energy changes by u - w while the
    Metropolis factor uses u alone. Here the A-B WCA reaches past rmin, inside the
    window, so the bonded populations would be weighted wrongly.
    """
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    updater.nlist.exclusions = ["bond"]
    with pytest.raises(ValueError, match=r"'bond'.*A.*B"):
        sim.run(1)


def test_bond_exclusion_with_no_interaction_inside_the_window_is_accepted():
    """With the A-B pair cut off at or below rmin, bonding inside the window removes nothing."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    updater.nlist.exclusions = ["bond"]
    _integrator_lj(sim).r_cut[("A", "B")] = 0.5
    sim.run(2)
    assert sim.timestep == 2


@pytest.mark.parametrize("exclusion", ["1-3", "1-4"])
def test_pair_force_excluding_bond_paths_is_refused(exclusion):
    """A 1-3 or 1-4 exclusion on a pair force switches off interactions with third
    particles whenever a dynamic bond forms, which the bond energy does not account for,
    even when DyBond's own neighbor list has no such exclusion."""
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    lj = _integrator_lj(sim)
    lj.nlist = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[exclusion])
    with pytest.raises(ValueError, match=f"'{exclusion}'"):
        sim.run(1)


def _integrator_harmonic(sim):
    """The Harmonic bond force in sim's integrator."""
    return next(f for f in sim.operations.integrator.forces
                if isinstance(f, hoomd.md.bond.Harmonic))


def test_bond_force_missing_from_the_integrator_is_refused():
    """Metropolis must weigh bonds with the potential the dynamics samples.

    With no bond force of DyBond's class in the integrator, bonds would form and break
    by an energy that molecular dynamics never applies.
    """
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    sim.operations.integrator.forces.remove(_integrator_harmonic(sim))
    with pytest.raises(ValueError, match="integrator"):
        sim.run(1)


def test_bond_force_with_other_parameters_than_the_integrator_is_refused():
    """DyBond's bond force must match the integrator's for the dynamic bond type."""
    sim, updater = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    other = hoomd.md.bond.Harmonic()
    other.params["A-B"] = dict(k=50.0, r0=1.0)
    updater["A", "B"] = dict(bond=other, bond_typename="A-B", rmin=0.5, rmax=1.3,
                             selfAvoidFlag=False, metropolisFlag=False, kon=10.0, koff=10.0)
    with pytest.raises(ValueError, match="integrator"):
        sim.run(1)


def test_bond_force_counted_twice_by_the_integrator_is_refused():
    """Two forces of the bond's class both act on every bond: the MD energy is twice DyBond's."""
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    twin = hoomd.md.bond.Harmonic()
    twin.params["A-B"] = dict(k=200.0, r0=1.0)
    sim.operations.integrator.forces.append(twin)
    with pytest.raises(ValueError, match="integrator"):
        sim.run(1)


@pytest.mark.parametrize("change", ["parameters", "removed"])
def test_bond_force_changed_after_attach_is_refused_at_the_next_sweep(change):
    """DyBond copies the bond parameters at attach, so a later change must not pass silently."""
    sim, _ = _frozen_pair_updater(dict(kon=10.0, koff=10.0))
    sim.run(1)
    harm = _integrator_harmonic(sim)
    if change == "parameters":
        harm.params["A-B"] = dict(k=50.0, r0=1.0)
    else:
        sim.operations.integrator.forces.remove(harm)
    with pytest.raises(ValueError, match="integrator"):
        sim.run(1)


@pytest.mark.parametrize("make_params,potential", [
    (lambda: dict(k=-10.0, r0=1.0), hoomd.md.bond.Harmonic),
    (lambda: dict(k=-10.0, r0=1.5, epsilon=1.0, sigma=0.9, delta=0.0), hoomd.md.bond.FENEWCA),
    (lambda: dict(k=10.0, r0=1.5, epsilon=-1.0, sigma=0.9, delta=0.0), hoomd.md.bond.FENEWCA),
    (lambda: dict(k_b=-10.0, l_min=0.7, l_c1=0.9, l_c0=1.2, l_max=1.4), hoomd.md.bond.Tether),
], ids=["harmonic_k", "fene_k", "fene_epsilon", "tether_k_b"])
def test_bond_potential_that_can_be_negative_is_refused(make_params, potential):
    """A free pair forms with P_on exp(-u / kT), which a negative energy pushes above one.

    Each supported potential is non-negative when its stiffness and energy parameters
    are; a negative one makes the per-sweep probability saturate, biasing the
    equilibrium constant the same way an over-large rate does.
    """
    force = potential()
    force.params["A-B"] = make_params()
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sim, cell, thermo, n, dt = _make_sim(pos, [0, 1], ["A", "B"], ["A-B"], 10.0, seed=71,
                                         frozen=True, device=hoomd.device.CPU,
                                         bond_force=force)
    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["A", "B"] = dict(bond=force, bond_typename="A-B", rmin=0.5, rmax=1.3,
                             selfAvoidFlag=False, metropolisFlag=True, kon=10.0, koff=10.0)
    sim.operations.updaters.append(updater)
    with pytest.raises(ValueError, match="negative"):
        sim.run(1)


NO_RELEASE = 0xFFFFFFFF


@pytest.mark.parametrize("pair,release,follows", [
    ((0.0, 3, 7), (0.0, 3, NO_RELEASE), True),    # no release at the site: always eligible
    ((0.6, 3, 7), (0.5, 3, 9), True),             # drawn after the release
    ((0.4, 3, 7), (0.5, 3, 9), False),            # drawn before the release
    ((0.5, 3, 11), (0.5, 3, 9), True),            # tie: (3, 11) after released (3, 9)
    ((0.5, 3, 7), (0.5, 3, 9), False),            # tie: (3, 7) before released (3, 9)
    ((0.5, 1, 3), (0.5, 3, 9), False),            # tie: (1, 3) before released (3, 9)
    ((0.5, 3, 9), (0.5, 3, 9), False),            # the released pair itself
], ids=["no_release", "later", "earlier", "tie_after", "tie_before", "tie_lower_lo",
        "same_pair"])
def test_pair_follows_release_in_the_order_pairs_are_claimed(pair, release, follows):
    """A site freed by a break may bond only to a pair visited after that break.

    Pairs are claimed in the order (priority, lower tag, higher tag), so the release
    must be compared in the same order: comparing priorities alone refuses a pair that
    ties with the broken one even when it comes later, and a site never released must
    accept any priority, including exactly zero.
    """
    priority, lo, hi = pair
    release_priority, site, partner = release
    assert dyb._dybond.pair_follows_release(priority, lo, hi, release_priority, site,
                                            partner) is follows


def _harmonic_force(k, r0, bond_types=("R-R",)):
    f = hoomd.md.bond.Harmonic()
    for bt in bond_types:
        f.params[bt] = dict(k=k, r0=r0)
    return f


def _fene_force(k, r0, bond_types=("R-R",)):
    # sigma is chosen so the WCA part is already cut off at the separations
    # used below; the FENE stretching term then sets the whole bond energy.
    f = hoomd.md.bond.FENEWCA()
    for bt in bond_types:
        f.params[bt] = dict(k=k, r0=r0, epsilon=1.0, sigma=0.9, delta=0.0)
    return f


def _tether_force(bond_types=("R-R",)):
    f = hoomd.md.bond.Tether()
    for bt in bond_types:
        f.params[bt] = dict(k_b=10.0, l_min=0.7, l_c1=0.9, l_c0=1.2, l_max=1.4)
    return f


def _bond_energy(make_force, bond_type, separation, device):
    """Energy HOOMD itself assigns to one bond of this type at ``separation``.

    Measured rather than recomputed in the test, so the assertions below compare
    DyBond's acceptance factor against the same evaluator the integrator uses
    instead of against a formula reimplemented here.
    """
    snap = hoomd.Snapshot()
    snap.particles.N = 2
    snap.particles.types = ["R"]
    snap.particles.position[:] = [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]]
    snap.configuration.box = [20.0, 20.0, 20.0, 0, 0, 0]
    snap.bonds.types = [bond_type]
    snap.bonds.N = 1
    snap.bonds.typeid[:] = [0]
    snap.bonds.group[:] = [[0, 1]]

    sim = hoomd.Simulation(device=device(), seed=1)
    sim.create_state_from_snapshot(snap)
    force = make_force()
    integ = hoomd.md.Integrator(dt=1e-6)
    integ.forces.append(force)
    sim.operations.integrator = integ
    sim.run(0)
    return float(force.energy)


def _pair_lattice(separation, reps=4, spacing=5.0):
    """``reps**3`` well-separated pairs, each held at ``separation``."""
    pos = []
    for i in range(reps):
        for j in range(reps):
            for k in range(reps):
                base = np.array([i * spacing, j * spacing, k * spacing])
                pos.append(base)
                pos.append(base + np.array([separation, 0.0, 0.0]))
    pos = np.array(pos)
    pos -= pos.mean(axis=0)
    return pos, reps ** 3, reps * spacing + 2.0 * spacing


@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("potential", ["harmonic", "fene"])
def test_metropolis_uses_attached_bond_potential(device_id, device, potential):
    """Bound fraction must follow the energy of the *attached* potential.

    A pair frozen at fixed separation is a two-state Markov chain with per-sweep
    probabilities p_on = k_on n dt exp(-U_b/kT) and p_off = k_off n dt, so its
    stationary bound fraction is p_on / (p_on + p_off). Here k_off is chosen from
    the independently measured U_b so that the correct answer is exactly 1/2. A
    plugin that evaluated some other bond form would land elsewhere: for these
    parameters the FENE bond costs ~1.4 kT more than the harmonic one at the same
    separation, which moves the bound fraction to ~0.2 or ~0.8.
    """
    make_force, _ = BOND_POTENTIALS[potential]
    sep, kT, cs = 1.25, 1.0, 1

    u_bond = _bond_energy(make_force, "R-R", sep, device)
    pos, n_pairs, box_L = _pair_lattice(sep)
    force = make_force()
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0] * len(pos), ["R"], ["R-R"], box_L, kT=kT, seed=11,
        frozen=True, device=device, bond_force=force)

    temp = kT     # rates follow the thermostat's kT (use_set_temperature defaults to True)

    kon = 300.0
    koff = kon * np.exp(-u_bond / temp)     # -> ideal bound fraction of 1/2
    assert koff * cs * dt < 1.0, "off-probability must stay below one"

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(cs), cell, thermo)
    updater["R", "R"] = dict(bond=force, bond_typename="R-R",
                             kon=kon, koff=koff,
                             rmin=0.8, rmax=1.3, r0=1.0,
                             metropolisFlag=True, selfAvoidFlag=True)
    spec = updater["R", "R"]
    sim.operations.updaters.append(updater)

    sim.run(3000)                                   # burn in
    samples = []
    for _ in range(2000):
        sim.run(5)
        samples.append(spec.bonds)
    measured = float(np.mean(samples)) / n_pairs

    assert abs(measured - 0.5) < 0.04, (
        f"[{device_id}/{potential}] bound fraction {measured:.3f} != 0.5 "
        f"predicted from the measured bond energy U_b = {u_bond:.4f} "
        f"at kT = {temp:.4f}")



# Pair interaction between the two sites of each moving pair: (sigma, r_cut, exclusions)
# of a WCA term, or None for no interaction.
_MOVING_PAIR_CASES = {
    "no_interaction": None,
    "interaction_kept_when_bonded": (1.0, 2.0 ** (1.0 / 6.0), []),
    "bond_exclusion_cut_below_rmin": (0.6, 0.6 * 2.0 ** (1.0 / 6.0), ["bond"]),
}


def _torus_pair_weights(L, kbond, r0, kT, wca, rmin, rmax, n_grid=160):
    """Configurational integrals of one pair's relative coordinate on a periodic cube.

    L (float): box side; the minimum-image separation ranges over the cube.
    kbond, r0 (float): harmonic bond U = kbond/2 (r - r0)^2.
    kT (float): temperature.
    wca (tuple or None): (sigma, r_cut, exclusions) of a shifted WCA pair term.
    rmin, rmax (float): the reaction window.
    Returns:
        tuple: (bonded integral, bonded integral inside the window, free integral).
    """
    x = (np.arange(n_grid) + 0.5) / n_grid * L - L / 2.0
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij", sparse=True)
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    dv = (L / n_grid) ** 3
    bonded = np.exp(-0.5 * kbond * (r - r0) ** 2 / kT)
    free = np.ones_like(r)
    if wca is not None:
        sigma, r_cut, exclusions = wca
        lj = lambda d: 4.0 * ((sigma / d) ** 12 - (sigma / d) ** 6)
        free = np.exp(-np.where(r < r_cut, lj(r) - lj(r_cut), 0.0) / kT)
        if "bond" not in exclusions:
            bonded = bonded * free
    window = (r > rmin) & (r < rmax)
    return bonded.sum() * dv, (bonded * window).sum() * dv, free.sum() * dv


@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("case", sorted(_MOVING_PAIR_CASES))
def test_moving_pairs_sample_the_bonded_boltzmann_distribution(device_id, device, case):
    """Under MD, bonding and positions together follow exp(-U/kT) times K per bond.

    Each of 16 A_i-B_i pairs reacts only with itself and interacts with no other pair,
    so each is an independent pair on the periodic box. Bonding and breaking are
    confined to rmin < r < rmax, but the equilibrium they sample is not: the bound and
    free populations are related by

        P_bound / P_free = K * int exp(-[u(r) + w(r)]/kT) dr / int exp(-w(r)/kT) dr,

    with K = k_on/k_off, u the bond energy, w the pair interaction the two sites feel
    while bonded and free (dropped from the bonded integral when a bond exclusion
    removes it), and both integrals over the whole box. A soft bond puts about two
    thirds of the bonded weight outside the window, so a window-limited integral would
    give P_bound near 0.3 instead of 0.55, and the bonded separations must follow
    exp(-u/kT) outside the window as well as inside.
    """
    wca = _MOVING_PAIR_CASES[case]
    n_pairs, L, kT, cs = 16, 5.0, 1.0, 10
    kbond, r0, rmin, rmax = 4.0, 1.0, 0.8, 1.3
    K, koff = 8.0, 0.2
    types = [f"{s}{i}" for i in range(n_pairs) for s in "AB"]
    bond_types = [f"A{i}-B{i}" for i in range(n_pairs)]
    harm = hoomd.md.bond.Harmonic()
    for bt in bond_types:
        harm.params[bt] = dict(k=kbond, r0=r0)
    pos = np.random.default_rng(3).uniform(-L / 2.0, L / 2.0, (2 * n_pairs, 3))
    sim, cell, thermo, n, dt = _make_sim(
        pos, list(range(2 * n_pairs)), types, bond_types, L, kT=kT, seed=41,
        device=device, bond_force=harm)
    sim.operations.integrator.dt = 0.005        # 2000 tau sampled, after a 100 tau burn-in
    lj = _integrator_lj(sim)
    for a, b in itertools.combinations_with_replacement(types, 2):
        partners = a[0] != b[0] and a[1:] == b[1:]
        if partners and wca is not None:
            lj.params[(a, b)] = dict(epsilon=1.0, sigma=wca[0])
            lj.r_cut[(a, b)] = wca[1]
        else:
            lj.params[(a, b)] = dict(epsilon=0.0, sigma=1.0)
            lj.r_cut[(a, b)] = 0.0
    cell.exclusions = [] if wca is None else wca[2]

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(cs), cell, thermo,
                                use_set_temperature=True)
    for i in range(n_pairs):
        updater[f"A{i}", f"B{i}"] = dict(
            bond=harm, bond_typename=bond_types[i], kon=K * koff, koff=koff,
            rmin=rmin, rmax=rmax, r0=r0, metropolisFlag=True, selfAvoidFlag=False)
    sim.operations.updaters.append(updater)

    sim.run(20000)                                  # burn in
    n_samples, interval = 4000, 100
    n_bound, n_outside = 0, 0
    for _ in range(n_samples):
        sim.run(interval)
        snap = sim.state.get_snapshot()
        group = np.asarray(snap.bonds.group)
        if len(group) == 0:
            continue
        d = snap.particles.position[group[:, 0]] - snap.particles.position[group[:, 1]]
        r = np.linalg.norm(d - L * np.round(d / L), axis=1)
        n_bound += len(r)
        n_outside += int(np.sum((r <= rmin) | (r >= rmax)))
    p_bound = n_bound / (n_samples * n_pairs)
    outside = n_outside / n_bound

    z_bonded, z_bonded_window, z_free = _torus_pair_weights(L, kbond, r0, kT, wca, rmin, rmax)
    ideal_p_bound = K * z_bonded / (K * z_bonded + z_free)
    ideal_outside = 1.0 - z_bonded_window / z_bonded
    assert abs(p_bound - ideal_p_bound) < 0.04, (
        f"[{device_id}/{case}] P_bound = {p_bound:.4f}, Boltzmann weight over the whole "
        f"box gives {ideal_p_bound:.4f}")
    assert abs(outside - ideal_outside) < 0.03, (
        f"[{device_id}/{case}] bonded fraction outside the window = {outside:.4f}, "
        f"exp(-u/kT) gives {ideal_outside:.4f}")



@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("kT", [0.7, 1.0, 1.4])
def test_temperature_switch_keeps_each_pair_in_detailed_balance(device_id, device, kT):
    """With the temperature switch, each pair still samples K(T) exp(-u/kT).

    The switch blends each rate between its low- and high-temperature values,
    k(T) = (1 - g) k + g k_melt with g = (1 + tanh(alpha (T - Tmelt))) / 2. A pair
    frozen at fixed separation is then a two-state chain with per-sweep probabilities
    p_on = k_on(T) n dt exp(-u/kT) and p_off = k_off(T) n dt, so its bound fraction is
    p_on / (p_on + p_off), provided forming, breaking and the Metropolis factor all use
    the same temperature in a sweep. The rates follow DNA hybridization in form: a
    temperature-independent on-rate and an off-rate that rises through the melting
    temperature. A soft switch (alpha = 3) puts g at 0.14, 0.50 and 0.92 at the three
    set temperatures, so the blend itself is tested, not only its two limits; ignoring
    the switch would give a bound fraction near 0.94 at every temperature.
    """
    sep, cs, Tmelt, alpha = 1.2, 1, 1.0, 3.0
    kon, koff, kon_melt, koff_melt = 200.0, 5.0, 200.0, 200.0
    make_force = lambda: _harmonic_force(30.0, 1.0)
    u_bond = _bond_energy(make_force, "R-R", sep, device)
    pos, n_pairs, box_L = _pair_lattice(sep)
    force = make_force()
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0] * len(pos), ["R"], ["R-R"], box_L, kT=kT, seed=19,
        frozen=True, device=device, bond_force=force)

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(cs), cell, thermo,
                                use_set_temperature=True)
    updater["R", "R"] = dict(bond=force, bond_typename="R-R", kon=kon, koff=koff,
                             rmin=0.8, rmax=1.3, r0=1.0, metropolisFlag=True,
                             selfAvoidFlag=True, Tmelt=Tmelt, alpha=alpha,
                             kon_melt=kon_melt, koff_melt=koff_melt)
    spec = updater["R", "R"]
    sim.operations.updaters.append(updater)

    sim.run(2000)                                   # burn in
    samples = []
    for _ in range(2000):
        sim.run(5)
        samples.append(spec.bonds)
    measured = float(np.mean(samples)) / n_pairs

    g = 0.5 * (1.0 + np.tanh(alpha * (kT - Tmelt)))
    p_on = ((1 - g) * kon + g * kon_melt) * cs * dt * np.exp(-u_bond / kT)
    p_off = ((1 - g) * koff + g * koff_melt) * cs * dt
    ideal = p_on / (p_on + p_off)
    # Tolerance about 7 standard errors, and below the 0.04 a Metropolis factor taken
    # at a different temperature from the switch would shift it at kT = 0.7 or 1.4.
    assert abs(measured - ideal) < 0.015, (
        f"[{device_id}] kT = {kT}: bound fraction {measured:.4f}, switch and Metropolis "
        f"at the set temperature give {ideal:.4f} (g = {g:.3f}, U_b = {u_bond:.4f})")


@pytest.mark.parametrize("device_id,device", _available_devices())
@pytest.mark.parametrize("potential", sorted(BOND_POTENTIALS))
def test_bond_potential_selects_matching_plugin_class(device_id, device, potential):
    """Each supported bond form instantiates its own templated plugin class.

    Guards the dispatch in DyBond._attach_hook, which derives the plugin class
    from the HOOMD potential's _cpp_class_name: a renamed evaluator upstream
    would otherwise fail silently or fall back to the wrong energy.
    """
    make_force, expected = BOND_POTENTIALS[potential]
    pos, n_pairs, box_L = _pair_lattice(1.25, reps=2)
    force = make_force()
    sim, cell, thermo, n, dt = _make_sim(
        pos, [0] * len(pos), ["R"], ["R-R"], box_L, kT=1.0, seed=5,
        frozen=True, device=device, bond_force=force)

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater["R", "R"] = dict(bond=force,
                             bond_typename="R-R", kon=300.0, koff=10.0,
                             rmin=0.8, rmax=1.3, r0=1.0, selfAvoidFlag=True)
    spec = updater["R", "R"]
    sim.operations.updaters.append(updater)
    sim.run(1)

    suffix = "GPU" if device_id == "gpu" else ""
    assert type(spec._cpp_obj).__name__ == expected + suffix


def test_dybond_missing_self_avoid_flag_raises():
    """Verify that DyBond.__init__ raises TypeError when selfAvoidFlag is omitted."""
    harm = hoomd.md.bond.Harmonic()
    harm.params["A-B"] = dict(k=200.0, r0=1.0)
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'selfAvoidFlag'"):
        GPU_DyBond(
            name="A-B",
            bond=harm,
            kon=10.0,
            koff=0.1,
            rmin=0.8,
            rmax=1.2,
            nameA="A",
            nameB="B"
        )


def test_updater_setitem_missing_self_avoid_flag_raises():
    """Verify that DyBondUpdater.__setitem__ raises KeyError when selfAvoidFlag is missing in dict."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 0], ["P"], ["P-P"], 20.0, frozen=True)
    harm = hoomd.md.bond.Harmonic()
    harm.params["P-P"] = dict(k=200.0, r0=1.0)
    sim.operations.integrator.forces.append(harm)

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    with pytest.raises(KeyError, match=r"Missing required parameter\(s\) for dynamic bond: selfAvoidFlag"):
        updater[('P', 'P')] = {
            'bond': harm,
            'bond_typename': 'P-P',
            'kon': 10.0,
            'koff': 0.1,
            'rmin': 0.8,
            'rmax': 1.2,
        }


def test_updater_setitem_accepts_self_avoid_flag():
    """Verify that DyBondUpdater.__setitem__ properly parses selfAvoidFlag and selfAvoidingFlag."""
    pos = np.array([[0, 0, 0], [1.0, 0, 0]], float)
    sim, cell, thermo, _, dt = _make_sim(pos, [0, 0], ["P"], ["P-P"], 20.0, frozen=True)
    harm = hoomd.md.bond.Harmonic()
    harm.params["P-P"] = dict(k=200.0, r0=1.0)
    sim.operations.integrator.forces.append(harm)

    updater = GPU_DyBondUpdater(hoomd.trigger.Periodic(1), cell, thermo)
    updater[('P', 'P')] = {
        'bond': harm,
        'bond_typename': 'P-P',
        'kon': 10.0,
        'koff': 0.1,
        'rmin': 0.8,
        'rmax': 1.2,
        'selfAvoidFlag': False,
    }
    assert updater[('P', 'P')].selfAvoidFlag is False

    updater[('P', 'P')] = {
        'bond': harm,
        'bond_typename': 'P-P',
        'kon': 10.0,
        'koff': 0.1,
        'rmin': 0.8,
        'rmax': 1.2,
        'selfAvoidingFlag': True,
    }
    assert updater[('P', 'P')].selfAvoidFlag is True

