# DyBond

Dynamic Bonding plugin for **HOOMD-blue v7**. This repository contains updates to the DyBond plugin to make it compatible with the Python API, modular architecture, and GPU/HIP features of HOOMD-blue v7.

---

## Overview

**DyBond** enables molecular dynamics simulations in HOOMD-blue where chemical or physical bonds form and break dynamically. Bonding decisions are made during the simulation run using distance thresholds and Metropolis Monte Carlo criteria, allowing the simulation of reversible polymer networks, self-assembling systems, supramolecular chemistry, and more.

### Key Features
- **Dynamic Bond Formation & Cleavage**: Define bond-forming and bond-breaking rates ($k_{\text{on}}$, $k_{\text{off}}$) and range limitations ($r_{\text{min}}$, $r_{\text{max}}$). The rates are per unit time: each sweep converts them to probabilities $k\,\Delta t\,n_{\text{period}}$ with the `dt` of the active `sim.operations.integrator`, looked up at every sweep (one Python call per sweep), so assigning `integrator.dt` or replacing the integrator takes effect at the next sweep; a dt that would make a per-sweep probability exceed one raises `ValueError` at that sweep.
- **Per-Pair Trials**: with `DyBondUpdater(..., allPairs=True)` (the default), every candidate pair inside $[r_{\text{min}}, r_{\text{max}}]$, bonded or free, is a two-state system visited once per sweep, in the order of a priority drawn from the pair's own random stream: a bonded pair breaks with probability $P_{\text{off}}$, freeing its sites for the pairs that follow, and a free pair whose sites are both free forms with probability $P_{\text{on}}$. A site with $m$ candidate partners therefore binds at $m$ times the single-pair rate, as the per-pair two-state model requires, and every sweep leaves the per-pair equilibrium distribution invariant at any time step for which every per-sweep probability $k\,\Delta t\,n$ (period $n$) is at most one, under the conditions listed in [Conditions for equilibrium sampling](#conditions-for-equilibrium-sampling); attaching an updater whose rates exceed that, or any negative or non-finite rate, raises `ValueError`. Each reactive site carries at most one dynamic bond, and an initial state that gives a site more than one raises `ValueError` at attach, before anything is attached, so the state can be corrected and the run repeated. Force-dependent unbinding multiplies $P_{\text{off}}$ by a force factor and is not covered by this guarantee. The CPU and GPU paths form and break the same bonds. Every reaction that binds a given particle type belongs in one `DyBondUpdater`: attaching a second updater that shares a reactive type raises `ValueError`, since each updater tracks site occupancy only for its own bonds. With `allPairs=False` each free site proposes a single partner, chosen by `nearestNeighbor`. A bond can break only while its length lies inside the window in which it could have formed.
- **Self-Avoidance**: `selfAvoidFlag` (required boolean parameter) specifies whether to exclude candidate partners belonging to the same molecule, where molecules are traced from the *static* bond topology when the updater is configured. Set it to `False` to permit intramolecular bonding, which is how loop defects form in a network of multi-arm building blocks, or `True` to enforce intermolecular-only bonding. The flag is honored identically by the CPU and GPU candidate searches.
- **Temperature Source**: `DyBondUpdater(..., use_set_temperature=True)`. By default the temperature switch and the Metropolis factor use the `kT` of the integrator's single Langevin or Brownian method, looked up at every sweep (one Python call per sweep), so assigning `method.kT` (a new value or Variant), replacing the method, or replacing `sim.operations.integrator` takes effect at the next sweep. That is the temperature of the ensemble the thermostat samples, so bonds sample a fixed $K(T)\,e^{-\beta u}$. An integrator with no such method, or with more than one, raises `ValueError` at attach; for it, such as NVE, pass `use_set_temperature=False`, which uses the instantaneous translational kinetic temperature from the `thermo` compute. That temperature follows the velocities (relative fluctuation $\sqrt{2/(3N)}$), and a steep switch turns its fluctuations into rate fluctuations shared by every bond.
- **HOOMD-blue 7 Compatibility**: Full compatibility with the `hoomd.Simulation` workflow, triggers, and operations API.
- **GPU Acceleration**: Native GPU-accelerated bonding checks and event compaction built using CUDA/HIP.

---

## Conditions for equilibrium sampling

With `allPairs=True`, each per-pair move is reversible with respect to the target $\pi(b \mid x) \propto \prod_{e \in b} (k_{\text{on}}/k_{\text{off}})\, e^{-\beta u(r_e)}$, so every sweep leaves it invariant for any fixed visiting order, and the sweep averaged over visiting orders satisfies detailed balance. Alternating sweeps with molecular dynamics then samples the joint distribution of positions and bonds. These statements hold under the following conditions.

Checked by DyBond (a violation raises `ValueError`):

- every rate is finite and non-negative, and $k\,\Delta t\,n \le 1$ for every rate, at attach and after any change of `dt`;
- with the temperature switch on, `Tmelt` and `alpha` are finite;
- no particle starts with more than one dynamic bond;
- no two updaters on one simulation bind the same particle type;
- each particle-type pair has at most one reaction, checked when a reaction is added and at attach. Assigning `updater[A, B]` again replaces that pair's reaction, whichever order the two types are named in, and `updater[A, B]` or `updater[B, A]` returns it; a key naming groups of types replaces only a reaction on all of its pairs, and a reaction assigned under a key must cover exactly the key's pairs. `append` of a reaction on a pair another reaction already covers raises, and the reactions cannot change while the updater is attached (`RuntimeError`). The target above has one $k_{\text{on}}/k_{\text{off}}$ and one bond energy per pair, and the sweep frees sites per reaction. Reactions with different bond types on distinct pairs may share one bond force;
- with `use_set_temperature=True` (the default), the integrator holds exactly one Langevin or Brownian method, and its filter includes every particle of a reactive type (a rigid constituent counts through its body's centre); checked at attach and whenever that method or its filter changes;
- the neighbor list has no `1-3` or `1-4` exclusion, at attach and at every sweep. Candidates come from the neighbor list, and such an exclusion removes a candidate whenever a dynamic bond completes the excluded path, so the candidate pairs would depend on the bonds. Use `exclusions=[]`, or exclusions fixed by static topology such as `body`;
- forming a bond changes the energy by the bond energy alone, at attach and at every sweep: a pair force in the integrator excludes no `1-3` or `1-4` pairs, and excludes `bond` pairs only if its cutoff between each reaction's two types is at most `rmin`. A `bond` exclusion removes the pair interaction $w(r)$ once two sites bond, so the energy changes by $u - w$ while the Metropolis factor uses $u$; that is harmless only where $w = 0$ throughout the window. Keep the interaction in both states (`exclusions=[]`) or give the sites none inside the window;
- the active integrator holds exactly one force of each reaction's bond class, with the same parameters for the reaction's bond type as when DyBond attached, at attach and at every sweep. DyBond copies the parameters at attach, so a changed, removed or doubled force would make bonds form and break with a potential the dynamics does not sample. An equivalent force in a replacement integrator passes;
- with Metropolis on, the bond potential cannot be negative: `k` (Harmonic), `k` and `epsilon` (FENEWCA) and `k_b` (Tether) are non-negative. A free pair forms with probability $k_{\text{on}}\,\Delta t\,n\,e^{-\beta u}$, which a negative $u$ can push above one.

Not checked; the setup must ensure them:

1. **Rates are positive.** A zero rate is accepted but makes the reaction irreversible: with $k_{\text{off}} = 0$, bonds never break and the state is absorbed in whatever matching forms first. The temperature switch blends each rate between its two values with a weight $g \in [0, 1]$ that saturates to exactly 0 or 1 in floating point once $|\alpha (T - T_{\text{melt}})| \gtrsim 19$, so a zero `kon_melt` or `koff_melt` (or `kon`, `koff`) becomes an exactly zero rate on that side of the transition.
2. **Topology and particle types do not change after attach.** Molecules (for self-avoidance) and the reactive particles are traced once, when the updater is configured.
3. **Single rank.** MPI domain decomposition is untested.

A sweep visits candidate pairs, bonded or free, in the order (priority, lower tag, higher tag); a site freed by a break takes only pairs that come after the broken pair in that same order, so exact ties in priority are settled identically for bonded and free pairs. With the temperature switch, forming, breaking and the Metropolis factor all use the sweep's one temperature, so each sweep satisfies detailed balance with $k_{\text{on}}/k_{\text{off}}$ replaced by $k_{\text{on}}(T)/k_{\text{off}}(T)$; at a fixed set temperature (`use_set_temperature=True`, the default) the target below holds with that ratio; with the kinetic temperature (`False`) $T$ depends on the velocities and the bonds have no fixed-temperature target. The window restricts where bonds form and break, not the distribution sampled: the joint target is $\pi(x, b) \propto e^{-\beta U_0(x)} \prod_{e \in b} (k_{\text{on}}/k_{\text{off}})\, e^{-\beta u(r_e)}$ with no window factor, so a single pair's association constant is $(k_{\text{on}}/k_{\text{off}}) \int e^{-\beta [u(r) + w(r)]}\, d^3r$ over all separations. Bonds whose length lies outside the formation window can neither form nor break, so the bond state is irreducible only together with the dynamics that moves pairs back into the window. Force-dependent unbinding (`force_a`), `metropolisFlag=False`, the kinetic-temperature default, and `allPairs=False` do not sample this target.

## Installation

DyBond-v2 is a HOOMD-blue plugin: it is compiled against an installed HOOMD-blue and
installed into it. HOOMD-blue is not on PyPI; conda-forge is the supported route here.

### Tested configurations

| Platform | HOOMD-blue | Compiler | Python | Device |
|---|---|---|---|---|
| Linux x86_64 (Apptainer image `cuda12.8.1-cudnn9.8.0-ubuntu24.04.2`) | 5.3.1, conda-forge GPU build | conda-forge `gxx` 14.4, `cuda-nvcc` 12.8 | 3.13 | NVIDIA A100 and CPU |
| macOS 26 arm64 | 5.3.1 and 7.2.2, conda-forge CPU builds | conda-forge `clang++` 21 | 3.12 | CPU |

HOOMD-blue 4 or newer is required. GPU builds have been tested with CUDA 12.8 only. DyBond-v2 compiles against the HIP compatibility headers that HOOMD-blue
ships, so a HOOMD-blue release without them will need a port.

### CPU (Linux or macOS)

```bash
conda create -n dybond -c conda-forge python=3.12 hoomd cmake "eigen=3" pybind11 gsd numpy pytest cxx-compiler
conda activate dybond
bash install.sh
cd tests && python -m pytest
```

### GPU (Linux, NVIDIA)

The packages below match the tested GPU configuration. `cuda-toolkit` supplies `nvcc` and
the CUDA development libraries (cuFFT, cuSOLVER, cuSPARSE, cuBLAS, the profiler API) that
HOOMD-blue's CMake package requires; `cuda-nvcc` alone is not enough.

```bash
conda create -n dybond -c conda-forge python=3.13 "hoomd=5.3.1=*gpu*" "cuda-version=12.8" cuda-toolkit \
    cmake "eigen=3" pybind11 gsd numpy pytest cxx-compiler
conda activate dybond
bash install.sh
cd tests && python -m pytest      # the CPU/GPU agreement test runs only where a GPU is visible
```

### `install.sh`

The script builds against the HOOMD-blue of the active interpreter (`python3`, or `PYTHON` if
set) and installs into it. It checks for `cmake`, `hoomd`, `numpy`, `pybind11`, and `gsd`, and
stops with a message if any is missing; it never installs or replaces packages. It warns when
`nvcc` and HOOMD-blue's CUDA version differ. The build is portable by default; set
`DYBOND_ARCH=native` (or, for example, `x86-64-v3`) to tune for a processor family.

### Pitfalls

- **Compiler family.** A plugin must be compiled with the compiler family HOOMD-blue was built
  with. With a different one, C++ names can be mangled differently, and the link fails with
  undefined `hoomd::BondedGroupData<...>` symbols (seen with Apple clang 17 against conda-forge
  HOOMD-blue, built with clang 21). With a conda-forge HOOMD-blue install `cxx-compiler`;
  `install.sh` then uses it unless `CXX` is set.
- **Eigen 3.** HOOMD-blue's CMake package requires Eigen 3. A current conda-forge environment
  may install Eigen 5, which CMake reports as an incompatible version; install `eigen=3`.
- **One Python.** The module is a Python extension module and does not link `libpython`, so it
  loads in interpreters that embed Python statically, such as conda's on macOS.

## Quick Start Example

Here is a basic script demonstrating how to configure and run the DyBond plugin in a HOOMD-blue v7 simulation:

```python
import hoomd
from hoomd.md import nlist, bond
from hoomd.dybond import DyBond, DyBondUpdater

# 1. Initialize simulation and state
device = hoomd.device.CPU()
sim = hoomd.Simulation(device=device, seed=42)
sim.create_state_from_gsd("init.gsd")

# 2. Setup standard MD integrator and forces
integrator = hoomd.md.Integrator(dt=0.005)
langevin = hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0)
integrator.methods.append(langevin)

# Define standard potential (e.g. Harmonic) for the dynamic bonds
harmonic = bond.Harmonic()
harmonic.params['patch'] = dict(k=30.0, r0=1.0)
integrator.forces.append(harmonic)
sim.operations.integrator = integrator

# 3. Setup Cell neighbor list & Thermodynamic quantities compute
cell = nlist.Cell(buffer=0.4)
thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
sim.operations.computes.append(thermo)

# 4. Define Dynamic Bond behavior
# Form bonds between 'patch_A' and 'patch_B' with given rates and ranges
dybond_pot = DyBond(
    name="patch", 
    bond=harmonic, 
    kon=100.0, 
    koff=2.06e-7, 
    rmin=0.8, 
    rmax=1.2,
    nameA="patch_A",
    nameB="patch_B",
    selfAvoidFlag=True
)

# 5. Add DyBondUpdater to simulation
# The updater checks for bond formation and cleavage at regular periods
dybond_updater = DyBondUpdater(
    trigger=hoomd.trigger.Periodic(10), 
    nlist=cell, 
    thermo=thermo
)
dybond_updater.append(dybond_pot)
sim.operations.updaters.append(dybond_updater)

# 6. Run simulation
sim.run(10000)
```

---

## Project Structure

```bash
DyBond/
├── src/
│   ├── cpp/              # C++ and CUDA source files (CPU and GPU/HIP logic)
│   └── dybond/           # Python package wrapper modules
├── tests/                # Unit tests (reference and integrated HOOMD plugin tests)
├── CMakeLists.txt        # CMake build configuration
├── install.sh            # Environment-agnostic compile and install script
├── LICENSE               # MIT License
└── README.md             # This file
```

---

## Modifications

- derivative-contributor: G. Hocky (with Claude), 2026-10-15, developed as `feature/set-temperature` from 09aef76 and carried onto main af24ffc —
  added an opt-in temperature source for the rate switch and Metropolis factor.
  `DyBondUpdater` (C++) gained `setTemperatureCallback(callable)`; when set, each sweep calls
  it with the timestep (GIL acquired) and passes the bonding code a
  one-element properties array whose kinetic-energy entry is `kT * translational_dof / 2`, so
  the unchanged CPU functions and GPU kernels (which compute `2 properties[0] / dof`) see the set
  temperature. Python `DyBondUpdater` gained `use_set_temperature` (default `False`; settable
  after attach, validated before it changes anything); its callback (held through a weak
  reference) evaluates the kT of the active `sim.operations.integrator`'s single
  Langevin/Brownian method, raising `ValueError` for any other count. Tests in `tests/test_set_temperature.py`.
  `DyBondBase` gained `setDt(dt)` (marks the GPU parameters dirty) and `DyBondUpdater` (C++)
  `setDtCallback(callable)`; Python installs a callback returning the active integrator's
  `dt`, called every sweep in every mode, so the probabilities `kon dt period` and
  `koff dt period` follow a `dt` change or an integrator replacement after attach.
  `DyBondUpdater._attach_hook` checks the integrator and, with the flag on, the thermostat
  before building any C++ object, raising a `ValueError` that is also a HOOMD
  `SimulationDefinitionError`, so HOOMD undoes the attach and a corrected simulation re-attaches
  on the next `run`. Motivation: the kinetic
  temperature of a few-thousand-particle system fluctuates by ~1 % (sqrt(2/(3N))), which a steep
  switch turns into large rate fluctuations shared by every bond.
- derivative-contributor: G. Hocky (with Claude), 2026-12-12, on `fix/enforce-sampling-conditions` —
  `DyBondUpdater(use_set_temperature=...)` now defaults to `True`: the temperature switch and
  the Metropolis factor follow the thermostat's set kT unless `False` is passed. An integrator
  without exactly one Langevin or Brownian method is refused at attach, with an error that names
  `use_set_temperature=False`. Tests in `tests/test_set_temperature.py` hold the new default and
  the explicit kinetic option; `test_metropolis_uses_attached_bond_potential` predicts at the
  set kT.
