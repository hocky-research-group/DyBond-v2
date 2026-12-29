# Copyright (c) 2009-2016 The Regents of the University of Michigan
# This file is part of the HOOMD-blue project, released under the BSD 3-Clause License.

from hoomd.dybond import _dybond
import hoomd
from hoomd import operation
from hoomd.md import _md
from hoomd.logging import log, Loggable, modify_namespace;
import math
import numpy as np
import weakref
from types import SimpleNamespace

__all__ = ['DyBond', 'DyBondUpdater']

#: Neighbor-list exclusions derived from bond paths: a dynamic bond completing such a path
#: removes a candidate pair, so the candidates would depend on the bonds.
_BOND_PATH_EXCLUSIONS = ('1-3', '1-4')

#: Parameters of each supported bond potential that keep its energy non-negative when they
#: are non-negative.
_NONNEGATIVE_BOND_PARAMS = {'Harmonic': ('k',), 'FENEWCA': ('k', 'epsilon'), 'Tether': ('k_b',)}


class _AttachError(hoomd.error.SimulationDefinitionError, ValueError):
    """Configuration error at attach: a ValueError that HOOMD's _attach rolls back.

    HOOMD undoes an operation's attach bookkeeping only for SimulationDefinitionError, so a
    corrected simulation can attach the updater again on the next run.
    """

class DyBond(metaclass = Loggable):
    def __init__(self,name,bond,kon,koff,rmin,rmax,nameA,nameB,selfAvoidFlag,
                 metropolisFlag = True,forceFlag = False):
        self.name = name
        self.bond = bond
        self.kon, self.koff = float(kon), float(koff)
        self.rmin, self.rmax = float(rmin), float(rmax)
        self.names = []
        self[nameA,nameB]
        self.selfAvoidFlag = bool(selfAvoidFlag)
        self.metropolisFlag = metropolisFlag
        self.forceFlag = forceFlag
        self.temperatureFlag = False
        self.r0 = self.get_r0()

    def get_r0(self):
        """Determine equilibrium/target distance r0 from the HOOMD bond object.

        Extracts 'r0' directly for Harmonic / FENE bonds, or the average of
        l_c1 and l_c0 for Tether bonds. Raises ValueError if r0 cannot be resolved.
        """
        params = None
        bond_name = self.name
        if hasattr(self, '_simulation') and self._simulation is not None and isinstance(bond_name, int):
            bond_name = self._simulation.state.bond_types[bond_name]

        if hasattr(self.bond, 'params'):
            try:
                params = self.bond.params[bond_name]
            except (KeyError, IndexError, TypeError):
                if isinstance(bond_name, int) and hasattr(self.bond.params, 'keys'):
                    keys = list(self.bond.params.keys())
                    if 0 <= bond_name < len(keys):
                        params = self.bond.params[keys[bond_name]]
                elif hasattr(self.bond.params, 'keys') and len(self.bond.params.keys()) == 1:
                    params = self.bond.params[list(self.bond.params.keys())[0]]

        if params is None and hasattr(self.bond, '_cpp_obj') and hasattr(self.bond._cpp_obj, 'getParams'):
            try:
                cpp_params = self.bond._cpp_obj.getParams(bond_name)
                if hasattr(cpp_params, 'asDict'):
                    params = cpp_params.asDict()
                elif hasattr(cpp_params, 'r_0'):
                    return float(cpp_params.r_0)
                elif hasattr(cpp_params, 'l_c0') and hasattr(cpp_params, 'l_c1'):
                    return 0.5 * float(cpp_params.l_c1 + cpp_params.l_c0)
            except Exception:
                params = None

        if params is not None:
            if 'r0' in params:
                return float(params['r0'])
            if 'l_c0' in params and 'l_c1' in params:
                return 0.5 * float(params['l_c1'] + params['l_c0'])

        raise ValueError(
            f"Cannot determine r0 for bond type '{bond_name}' from bond object {self.bond}. "
            "Bond parameters must specify 'r0' (e.g. Harmonic, FENEWCA) or 'l_c0' and 'l_c1' (Tether)."
        )

    def add_particles(self, A, B):
        A = str(A) if isinstance(A,int) else A
        B = str(B) if isinstance(B,int) else B
        if isinstance(A,str) and isinstance(B,str):
            self.names.append((A,B))
            return
        if (not isinstance(A,str)) and (not isinstance(B,str)):
            for a in A:
                for b in B:
                    self.names.append((a,b))
            return
        if isinstance(A,str):
            A,B = B,A
        for a in A:
            self.names.append((a,B))

    def setForceParams(self,a):
        self.forceFlag = True 
        self.a = a
    def setTemperatureParams(self,Tmelt, alpha, kon_melt, koff_melt):
        self.temperatureFlag = True
        self.Tmelt = Tmelt
        self.alpha = alpha
        self.kon_melt = kon_melt
        self.koff_melt = koff_melt
    def setSelfAvoidingFlag(self,flag):
        self.selfAvoidFlag = flag
    def setMetropolisFlag(self,flag):
        self.metropolisFlag = flag

    @log
    def bonds(self):
        if hasattr(self, '_cpp_obj'):
            return self._cpp_obj.getNumBonds()
        else:
            return -1

    def __getitem__(self,item):
        A,B = item
        self.add_particles(A,B)

    def _attach(self,sim):
        self._simulation = sim
        self._attach_hook()

    def _attach_hook(self):
        if self.forceFlag and self.temperatureFlag:
            raise Exception("Temperature flag and force flag cannot be set together")
        self.bond._attach(self._simulation)
        if isinstance(self.name, int):
            self.name = self._simulation.state.bond_types[self.name]
        bond_class = self.bond._cpp_class_name.replace("PotentialBond","")
        bond_params = self.bond._cpp_obj.getParams(self.name)
        bond_type = self._simulation.state.bond_types.index(self.name)
        self._convert_names(self._simulation.state.particle_types)
        if isinstance(self._simulation.device,hoomd.device.CPU):
            cls = getattr(_dybond,"DyBond"+bond_class)
        elif isinstance(self._simulation.device,hoomd.device.GPU):
            cls = getattr(_dybond,"DyBond"+bond_class+"GPU")
        self._cpp_obj = cls(self._simulation.state._cpp_sys_def,
                            bond_type, self.dt, self.period, bond_params,
                            float(self.kon), float(self.koff), float(self.rmin), float(self.rmax))
        self._cpp_obj.setMetropolisFlag(self.metropolisFlag)
        self._cpp_obj.setSelfAvoidingFlag(self.selfAvoidFlag)
        self._cpp_obj.setNearestNeighborFlag(self.nearestNeighbor)
        self._cpp_obj.setAllPairsFlag(self.allPairs)
        self._cpp_obj.setR0(self.r0)
        if self.forceFlag:
            self._cpp_obj.setForceParams(self.a)
        if self.temperatureFlag:
            self._cpp_obj.setTempParams(self.Tmelt, self.alpha, 
                                        self.kon_melt, self.koff_melt)
        for (typeA, typeB) in self.types:
            self._cpp_obj.addTypePair(typeA, typeB)
    
    def _convert_names(self, particle_names):
        self.types = []
        for (A,B) in self.names:
            typeA = particle_names.index(A)
            typeB = particle_names.index(B)
            self.types.append((typeA,typeB))
    def _set_time(self,dt,period,nearestNeighbor=True,allPairs=True):
        self.dt = dt
        self.period = period
        self.nearestNeighbor = nearestNeighbor
        self.allPairs = allPairs

class DyBondUpdater(operation.Updater):
    def __init__(self, trigger: hoomd.trigger.Trigger, nlist, thermo, nearestNeighbor=True,
                 allPairs=True, use_set_temperature=True):
        '''
        Creates an instance of the dybond updater.

        allPairs (bool): when True (default), every candidate pair inside
            [rmin, rmax], bonded or free, is a two-state system visited once per
            sweep in random order: a bonded pair breaks with P_off, a free pair
            whose sites are both free forms with P_on. A site with m candidate
            partners binds at m times the single-pair rate, and each sweep leaves
            the per-pair equilibrium distribution invariant at any time step with
            k * dt * period <= 1 for every rate (larger values are refused),
            under the conditions in the README section "Conditions for
            equilibrium sampling", some of which are not checked. When False, each free site
            proposes one partner, chosen by nearestNeighbor (nearest the rest length
            if True, else the first found).
        NOTE: Not tested for running using multiple GPU's using MPI

        kon and koff are rates per unit time. Each sweep turns them into probabilities with the
        dt of the active integrator, looked up at every sweep (a Python call per sweep), so
        assigning integrator.dt or replacing the integrator takes effect at the next sweep.

        use_set_temperature (bool): True (default) evaluates the temperature switch and the
            Metropolis factor at the kT of the integrator's single Langevin or Brownian
            method, looked up at every sweep (a Python call per sweep), so assigning method.kT
            or replacing the method or the integrator takes effect at the next sweep. The
            integrator must hold exactly one such method, whose filter covers every reactive
            particle; otherwise attaching, or the next sweep, raises ValueError. False uses
            the instantaneous translational kinetic temperature from thermo, which follows
            the velocities, so the bonds do not sample a fixed temperature; it is the choice
            for integrators without a Langevin or Brownian method (e.g. NVE).
        '''
        # initialize base class
        if isinstance(trigger, hoomd.trigger.Periodic):
            self.period = trigger.period
        elif isinstance(trigger, hoomd.trigger.And) or isinstance(trigger, hoomd.trigger.And): 
            for t in trigger.triggers:
                if hasattr(t,"period"):
                    self.period = t.period
                    break
        else:
            self.period = trigger
        super().__init__(trigger)
        self.nlist = nlist
        self.thermo = thermo
        self.nearestNeighbor = nearestNeighbor
        self.allPairs = allPairs
        self._use_set_temperature = bool(use_set_temperature)
        self.specs = {}

    @property
    def use_set_temperature(self):
        """True: rates follow the thermostat's set kT; False: the kinetic temperature."""
        return self._use_set_temperature

    @use_set_temperature.setter
    def use_set_temperature(self, value):
        value = bool(value)
        if hasattr(self, '_cpp_obj') and self._cpp_obj is not None:
            self._apply_temperature_source(value)   # raises before anything changes
        self._use_set_temperature = value

    def _apply_temperature_source(self, use_set_temperature):
        """Give C++ a per-sweep temperature callback (set kT) or none (kinetic temperature).

        use_set_temperature (bool): the source to apply. With True the active integrator must
        hold exactly one Langevin or Brownian method now and at every later sweep.
        """
        if not use_set_temperature:
            self._cpp_obj.setTemperatureCallback(None)
            return
        self._set_temperature(self._simulation.timestep)   # raises before anything changes
        ref = weakref.ref(self)

        def set_temperature(timestep):
            """kT for C++ at this sweep; weak reference avoids a C++/Python cycle."""
            updater = ref()
            if updater is None:
                raise RuntimeError("use_set_temperature: the DyBond updater no longer exists")
            return updater._set_temperature(timestep)

        self._cpp_obj.setTemperatureCallback(set_temperature)

    def _set_temperature(self, timestep):
        """Return the kT of the active integrator's single Langevin/Brownian method.

        timestep (int): timestep at which the method's kT Variant is evaluated.
        Looks up sim.operations.integrator and its methods at each call, so replacing either,
        or assigning method.kT, is followed; any other number of such methods is an error.
        """
        integrator = self._simulation.operations.integrator
        methods = [] if integrator is None else integrator.methods
        thermostats = [m for m in methods
                       if isinstance(m, (hoomd.md.methods.Langevin, hoomd.md.methods.Brownian))]
        if len(thermostats) != 1:
            raise ValueError("use_set_temperature needs exactly one Langevin or Brownian "
                             f"method in the integrator, found {len(thermostats)}; pass "
                             "use_set_temperature=False to use the kinetic temperature")
        self._check_thermostat_covers_reactive_particles(thermostats[0])
        kT = float(thermostats[0].kT(timestep))
        # NaN would make the Metropolis rejection false and accept every formation; kT = 0
        # is a valid quench and stops reactions in C++.
        if not (math.isfinite(kT) and kT >= 0):
            raise ValueError(f"use_set_temperature: the thermostat's kT = {kT} at timestep "
                             f"{timestep}; kT must be finite and non-negative")
        return kT

    def _check_thermostat_covers_reactive_particles(self, thermostat):
        """Checks that the thermostat integrates every reactive particle.

        thermostat (hoomd.md.methods.Method): the Langevin or Brownian method whose kT the
            rates use. A rigid constituent counts as covered when its body's centre is.

        The filter is evaluated only when the method or its filter object changes, since the
        particle types and bodies are fixed after attach.

        Raises:
            ValueError: a particle of a reactive type is outside the thermostat's filter.
        """
        key = (id(thermostat), id(thermostat.filter))
        if getattr(self, '_covered_thermostat', None) == key:
            return
        state = self._simulation.state
        snap = state.get_snapshot()
        if snap.communicator.rank == 0:
            reactive = {name for bond in self.dybonds for pair in bond.names for name in pair}
            type_ids = [i for i, t in enumerate(snap.particles.types) if t in reactive]
            tags = np.flatnonzero(np.isin(snap.particles.typeid, type_ids))
            covered = np.zeros(snap.particles.N, dtype=bool)
            covered[np.asarray(thermostat.filter(state), dtype=np.int64)] = True
            body = np.asarray(snap.particles.body, dtype=np.int64)
            for tag in tags:
                centre = body[tag]
                if not covered[tag] and not (0 <= centre != tag and covered[centre]):
                    raise ValueError(
                        f"use_set_temperature: the thermostat's filter leaves out reactive "
                        f"particle {int(tag)}, so the set kT is not that particle's "
                        "temperature; filter every reactive particle (or its rigid body)")
        self._covered_thermostat = key

    def _integrator_dt(self):
        """Return the dt of the active integrator, looked up at each call.

        Replacing sim.operations.integrator or assigning its dt is followed; no integrator is
        an error, and so is a dt that is not finite and positive: the per-sweep
        probabilities are k dt period, which a NaN dt would make accept every formation and
        no break, and a negative or zero dt would turn off.
        """
        integrator = self._simulation.operations.integrator
        if integrator is None:
            raise ValueError("DyBond rates need the integrator's dt, but the simulation has "
                             "no integrator")
        dt = float(integrator.dt)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"DyBond: integrator dt = {dt}; dt must be finite and positive")
        return dt

    def _apply_dt_source(self):
        """Give C++ a per-sweep callback that returns the active integrator's dt."""
        ref = weakref.ref(self)

        def integrator_dt():
            """dt for C++ at this sweep; weak reference avoids a C++/Python cycle."""
            updater = ref()
            if updater is None:
                raise RuntimeError("DyBond: the DyBond updater no longer exists")
            dt = updater._integrator_dt()
            updater._check_exclusions()
            updater._check_pair_exclusions()
            updater._check_bond_forces()
            if dt != updater._checked_dt:
                updater._check_sweep_probabilities(dt)
                updater._checked_dt = dt
            return dt

        self._cpp_obj.setDtCallback(integrator_dt)

    @property
    def dybonds(self):
        return list(dict.fromkeys(self.specs.values()))

    def __setitem__(self, key, value):
        if not isinstance(key, tuple) or len(key) != 2:
            raise KeyError("Key must be a tuple of two particle types, e.g. ('A', 'B')")
        self._check_detached()
        if isinstance(value, dict):
            required = ['bond', 'kon', 'koff', 'rmin', 'rmax']
            missing = [k for k in required if k not in value]
            if 'selfAvoidFlag' not in value and 'selfAvoidingFlag' not in value:
                missing.append('selfAvoidFlag')
            bond_name = value.get('bond_typename', value.get('name'))
            if bond_name is None:
                bond_typeid = value.get('bond_typeid')
                if bond_typeid is not None:
                    if hasattr(self, '_simulation') and self._simulation is not None:
                        bond_name = self._simulation.state.bond_types[int(bond_typeid)]
                    else:
                        bond_name = int(bond_typeid)
            if bond_name is None:
                missing.append('bond_typename')
            if missing:
                raise KeyError(f"Missing required parameter(s) for dynamic bond: {', '.join(missing)}")
            bond = value['bond']
            kon = float(value['kon'])
            koff = float(value['koff'])
            rmin = float(value['rmin'])
            rmax = float(value['rmax'])
            metropolisFlag = value.get('metropolisFlag', True)
            forceFlag = 'force_a' in value
            selfAvoidFlag = bool(value['selfAvoidFlag'] if 'selfAvoidFlag' in value else value['selfAvoidingFlag'])
            spec = DyBond(
                name=bond_name, bond=bond, kon=kon, koff=koff,
                rmin=rmin, rmax=rmax, nameA=key[0], nameB=key[1],
                selfAvoidFlag=selfAvoidFlag,
                metropolisFlag=metropolisFlag, forceFlag=forceFlag
            )
            if 'force_a' in value:
                spec.setForceParams(value['force_a'])
            if 'Tmelt' in value:
                spec.setTemperatureParams(
                    value['Tmelt'], value.get('alpha', 200.0),
                    value.get('kon_melt', 0.0), value.get('koff_melt', 0.0)
                )
        else:
            spec = value
        self._replace_reaction(key, spec)

    def __getitem__(self, key):
        '''Returns the reaction registered on the type pairs of key, in either order.'''
        if key in self.specs:
            return self.specs[key]
        pairs = self._key_pairs(key)
        for reaction in self.dybonds:
            if self._reaction_pairs(reaction) == pairs:
                return reaction
        raise KeyError(key)

    def _check_detached(self):
        '''
        Checks that the set of reactions may change.

        The C++ updater holds the reactions built at attach, so a change made while
        attached would not reach the sweep while the checks saw it.

        Raises:
            RuntimeError: the updater is attached.
        '''
        if self._attached:
            raise RuntimeError(
                "DyBond: reactions cannot be added or replaced while the updater is "
                "attached; remove it from the simulation's updaters, change the "
                "reactions, and add it again")

    def append(self, spec):
        '''
        Adds a reaction on each of its type pairs.

        spec (DyBond): the reaction; appending one already registered changes nothing.

        Raises:
            ValueError: another reaction already covers one of its type pairs, in
                either order of the two types.
        '''
        self._check_detached()
        self._check_one_reaction_per_pair(self.dybonds + [spec])
        for (a, b) in spec.names:
            self.specs[(a, b)] = spec

    @staticmethod
    def _type_pair(a, b):
        '''Returns the particle-type pair (a, b) as a sorted tuple of names.'''
        return tuple(sorted((str(a), str(b))))

    @classmethod
    def _reaction_pairs(cls, reaction):
        '''Returns the set of sorted type pairs a reaction covers.'''
        return {cls._type_pair(a, b) for (a, b) in reaction.names}

    @classmethod
    def _key_pairs(cls, key):
        '''
        Returns the set of sorted type pairs a key names, expanded as DyBond does.

        key (tuple): two particle types, either of which may be a group of types.
        '''
        expanded = SimpleNamespace(names=[])
        DyBond.add_particles(expanded, *key)
        return cls._reaction_pairs(expanded)

    def _check_one_reaction_per_pair(self, reactions):
        '''
        Checks that no particle-type pair has more than one reaction.

        reactions (list[DyBond]): the reactions to check; one listed twice counts once.

        The target distribution has one k_on / k_off and one bond energy per pair, and
        the sweep orders breaks and makes, and frees sites, per reaction. Two reactions
        on one pair have not been shown to sample a defined distribution.

        Raises:
            ValueError: two reactions cover the same type pair, naming the pair and
                both bond types.
        '''
        owner = {}
        for reaction in reactions:
            for (a, b) in reaction.names:
                pair = self._type_pair(a, b)
                other = owner.setdefault(pair, reaction)
                if other is not reaction:
                    raise ValueError(
                        f"DyBond: particle types {pair} already have a reaction with bond "
                        f"type {other.name!r}; a second reaction with bond type "
                        f"{reaction.name!r} on the same pair is not supported. Give each "
                        "type pair one reaction, or assign updater[A, B] to replace it")

    def _replace_reaction(self, key, spec):
        '''
        Registers spec under key, replacing the reactions on the key's type pairs.

        key (tuple): the two particle types, in either order; either may be a group.
        spec (DyBond): the new reaction, covering exactly the pairs the key names.

        Reactions that cover only pairs the key names are replaced; the new one takes
        the place of the first in the order of reactions. A reaction that also covers
        other pairs is not split.

        Raises:
            ValueError: spec covers other pairs than the key names, a reaction covering
                one of the key's pairs and another pair exists, or spec covers a pair
                another reaction holds.
        '''
        pairs = self._key_pairs(key)
        if self._reaction_pairs(spec) != pairs:
            raise ValueError(
                f"DyBond: key {key!r} names type pairs {sorted(pairs)}, but the "
                f"reaction with bond type {spec.name!r} covers "
                f"{sorted(self._reaction_pairs(spec))}")
        replaced = [r for r in self.dybonds if self._reaction_pairs(r) <= pairs]
        self._check_one_reaction_per_pair(
            [r for r in self.dybonds if not any(r is old for old in replaced)] + [spec])
        specs = {}
        for k, r in self.specs.items():
            if any(r is old for old in replaced):
                specs.setdefault(key, spec)
            else:
                specs[k] = r
        specs[key] = spec
        self.specs = specs

    def _claim_reactive_types(self):
        '''
        Registers this updater's reactive particle types with the simulation.

        Each updater tracks site occupancy only for the bonds it makes, so two
        updaters binding the same particle type could both bond one site.

        Raises:
            ValueError: another updater attached to the same simulation already
                binds one of this updater's reactive types.
        '''
        mine = {name for bond in self.dybonds for pair in bond.names for name in pair}
        claims = self._simulation.__dict__.setdefault('_dybond_reactive_types', {})
        for other, types in claims.items():
            shared = mine & types
            if other != id(self) and shared:
                raise ValueError(
                    f"DyBondUpdaters share reactive particle type(s) {sorted(shared)}; "
                    "put every reaction on these types in one DyBondUpdater")
        claims[id(self)] = mine

    def _check_initial_dynamic_bonds(self):
        '''
        Checks that no particle starts with more than one dynamic bond.

        Site occupancy is a flag per particle, so a site holding two dynamic
        bonds would read as free once either broke. Runs before anything is
        claimed or built, so a refused state leaves the updater unattached.

        A bond is dynamic when both its bond type and its endpoint particle types
        are one of this updater's reactions, as the C++ code decides which bonds
        it may break; a bond of a dynamic type between other particle types is
        static.

        Raises:
            ValueError: a particle carries two or more dynamic bonds.
        '''
        snap = self._simulation.state.get_snapshot()
        if snap.communicator.rank != 0 or snap.bonds.N == 0:
            return
        bond_ids = {t: i for i, t in enumerate(snap.bonds.types)}
        particle_ids = {t: i for i, t in enumerate(snap.particles.types)}
        n_types = len(snap.particles.types)
        reactions = []
        for bond in self.dybonds:
            name = (bond.name if isinstance(bond.name, str)
                    else self._simulation.state.bond_types[int(bond.name)])
            if name not in bond_ids:
                continue
            for a, b in bond.names:
                lo, hi = sorted((particle_ids[a], particle_ids[b]))
                reactions.append((bond_ids[name] * n_types + lo) * n_types + hi)
        group = np.asarray(snap.bonds.group)
        ends = np.asarray(snap.particles.typeid)[group]
        keys = ((np.asarray(snap.bonds.typeid) * n_types + ends.min(axis=1)) * n_types
                + ends.max(axis=1))
        dynamic = np.isin(keys, reactions)
        counts = np.bincount(group[dynamic].ravel(), minlength=snap.particles.N)
        over = np.flatnonzero(counts > 1)
        if over.size:
            tag = int(over[0])
            raise ValueError(
                f"DyBond: particle {tag} carries {counts[tag]} dynamic bonds in the "
                "initial state; each reactive site takes at most one")

    def _check_sweep_probabilities(self, dt):
        '''
        Checks that every rate gives a per-sweep probability of at most one.

        dt (float): integrator timestep the probabilities are built with.

        The sweep uses P = k * dt * period directly as a probability, so a larger
        value saturates at one and the sampled equilibrium constant is no longer
        k_on / k_off. The high-temperature rates count when the temperature
        switch is on, since the rate in use interpolates between the two.

        Raises:
            ValueError: a rate is negative or not finite, or a rate times dt
                times the updater period exceeds one.
        '''
        step = dt * self.period
        for bond in self.dybonds:
            names = ['kon', 'koff']
            if bond.temperatureFlag:
                names += ['kon_melt', 'koff_melt']
            if bond.temperatureFlag:
                for name in ('Tmelt', 'alpha'):
                    value = getattr(bond, name)
                    if not math.isfinite(value):
                        raise ValueError(
                            f"DyBond '{bond.name}': {name} = {value} is not finite")
            for name in names:
                rate = getattr(bond, name)
                if not math.isfinite(rate) or rate < 0:
                    raise ValueError(
                        f"DyBond '{bond.name}': {name} = {rate} is negative or not "
                        "finite; rates must be finite and non-negative")
                p = rate * step
                if p > 1.0 + 1e-9:
                    raise ValueError(
                        f"DyBond '{bond.name}': {name} * dt * period = {p:.3g} "
                        "exceeds 1, so the per-sweep probability would saturate "
                        "and bias the equilibrium constant; shorten the updater "
                        "period or lower the rate")

    def _bond_type_name(self, bond):
        '''Returns the bond type name of a DyBond spec, resolving a type id.

        bond (DyBond): a reaction of this updater.
        '''
        if isinstance(bond.name, str):
            return bond.name
        return self._simulation.state.bond_types[int(bond.name)]

    def _check_exclusions(self):
        '''
        Checks that the neighbor list excludes no pair by a bond path.

        Candidate pairs come from the neighbor list. A 1-3 or 1-4 exclusion removes a pair
        whenever a dynamic bond completes the excluded path, so the pairs a sweep may bond
        would depend on the bonds and the sweep would not sample the target distribution.
        Runs at attach and at every sweep, since the exclusions can be reassigned.

        Raises:
            ValueError: the neighbor list has a 1-3 or 1-4 exclusion.
        '''
        found = [e for e in self.nlist.exclusions if e in _BOND_PATH_EXCLUSIONS]
        if found:
            raise ValueError(
                f"DyBond: neighbor list exclusion(s) {', '.join(repr(e) for e in found)} "
                "follow the bonds, so the candidate pairs would depend on the dynamic bonds; "
                "give DyBond a neighbor list without them (exclusions fixed by static "
                "topology, such as 'body', are fine)")

    def _check_pair_exclusions(self):
        '''
        Checks that forming a bond changes the MD energy by the bond energy alone.

        The Metropolis factor uses the bond energy u(r). A pair force whose neighbor list
        excludes bonded pairs drops the interaction w(r) between two sites once they bond,
        so the energy changes by u - w instead. That is harmless only when w is zero
        wherever bonds form, i.e. the pair's cutoff is at or below rmin. A 1-3 or 1-4
        exclusion drops interactions with third particles, which no cutoff on the
        reactive pair rules out. Runs at attach and at every sweep.

        Raises:
            ValueError: a pair force in the integrator excludes 1-3 or 1-4 pairs, or
                excludes bonded pairs while interacting between a reaction's types
                beyond its rmin.
        '''
        integrator = self._simulation.operations.integrator
        forces = [] if integrator is None else list(integrator.forces)
        for force in forces:
            if not isinstance(force, hoomd.md.pair.Pair):
                continue
            exclusions = list(force.nlist.exclusions)
            paths = [e for e in exclusions if e in _BOND_PATH_EXCLUSIONS]
            if paths:
                raise ValueError(
                    f"DyBond: pair force {type(force).__name__} excludes "
                    f"{', '.join(repr(e) for e in paths)} pairs, so a dynamic bond switches "
                    "off interactions with third particles that the bond energy does not "
                    "account for; use a neighbor list without them")
            if 'bond' not in exclusions:
                continue
            for bond in self.dybonds:
                for (a, b) in bond.names:
                    r_cut = float(force.r_cut[(a, b)])
                    if r_cut > bond.rmin:
                        raise ValueError(
                            f"DyBond: pair force {type(force).__name__} excludes 'bond' "
                            f"pairs and acts between {a} and {b} up to r_cut = {r_cut:g}, "
                            f"beyond rmin = {bond.rmin:g}, so bonding inside the window "
                            "removes an interaction the Metropolis factor does not include; "
                            "remove the 'bond' exclusion or cut the pair off at or below rmin")

    def _check_bond_forces(self):
        '''
        Checks that molecular dynamics applies the bond potential DyBond weighs bonds with.

        The active integrator must hold exactly one force of each reaction's bond class,
        with the same parameters for the reaction's bond type as when DyBond attached
        (DyBond copies them then). An equivalent force in a replacement integrator passes.
        Runs at attach and at every sweep.

        Raises:
            ValueError: the integrator holds no such force, more than one, or one whose
                parameters differ.
        '''
        integrator = self._simulation.operations.integrator
        forces = [] if integrator is None else list(integrator.forces)
        for bond in self.dybonds:
            name = self._bond_type_name(bond)
            cls = type(bond.bond)
            same = [f for f in forces if type(f) is cls]
            if len(same) != 1:
                raise ValueError(
                    f"DyBond '{name}': the integrator holds {len(same)} {cls.__name__} bond "
                    "forces; it must hold exactly one, the potential DyBond weighs bonds with")
            expected = getattr(bond, '_attached_params', None)
            if expected is None:
                expected = dict(bond.bond.params[name])
            applied = dict(same[0].params[name])
            if applied != expected:
                raise ValueError(
                    f"DyBond '{name}': the integrator's {cls.__name__} parameters for "
                    f"'{name}' are {applied}, but DyBond weighs bonds with {expected}")

    def _check_bond_energy_sign(self):
        '''
        Checks that no Metropolis reaction can see a negative bond energy.

        A free pair forms with P_on exp(-u / kT). Each supported potential is non-negative
        when the parameters in _NONNEGATIVE_BOND_PARAMS are, and a negative u can push the
        product above one, where it saturates and biases the equilibrium constant.

        Raises:
            ValueError: one of those parameters is negative or not a number.
        '''
        for bond in self.dybonds:
            if not bond.metropolisFlag:
                continue
            cls = type(bond.bond).__name__
            name = self._bond_type_name(bond)
            params = bond.bond.params[name]
            for key in _NONNEGATIVE_BOND_PARAMS.get(cls, ()):
                value = float(params[key])
                if not value >= 0:
                    raise ValueError(
                        f"DyBond '{name}': {cls} {key} = {value} is negative, so the bond "
                        "energy can be negative and P_on exp(-u / kT) can exceed one")

    def _detach_hook(self):
        '''Releases the type claim, the objects this updater attached, and the bond parameters.'''
        self._release()
        self._covered_thermostat = None
        for bond in self.dybonds:
            bond._attached_params = None

    def _attach_hook(self):
        # validate before any C++ object or dependency attaches: HOOMD treats an operation with
        # a C++ object as attached and does not rerun this hook
        try:
            self._covered_thermostat = None
            # a registered reaction's pairs can change through DyBond.add_particles
            self._check_one_reaction_per_pair(self.dybonds)
            dt = self._integrator_dt()
            if self._use_set_temperature:
                self._set_temperature(self._simulation.timestep)
            self._check_sweep_probabilities(dt)
            self._check_exclusions()
            self._check_pair_exclusions()
            self._check_bond_forces()
            self._check_bond_energy_sign()
            self._check_initial_dynamic_bonds()
            self._claim_reactive_types()
        except ValueError as err:
            raise _AttachError(str(err)) from err
        # From here on the updater holds a claim and attaches HOOMD objects itself; a failure
        # gives all of it back, so HOOMD sees an unattached updater and can retry.
        self._held = []
        try:
            self._build(dt)
        except Exception as err:
            self._cpp_obj = None
            self._release()
            raise _AttachError(f"DyBond: attaching failed and was undone: {err}") from err

    def _hold(self, obj):
        """Attach a HOOMD object this updater depends on, and remember to detach it.

        obj (hoomd.operation._HOOMDBaseObject): neighbor list, thermo compute or bond force.
        """
        obj._attach(self._simulation)
        self._held.append(obj)

    def _release(self):
        """Detach every object _hold attached, newest first, and drop the type claim."""
        for obj in reversed(getattr(self, '_held', [])):
            obj._detach()
        self._held = []
        sim = getattr(self, '_simulation', None)
        if sim is not None:
            sim.__dict__.get('_dybond_reactive_types', {}).pop(id(self), None)

    def _build(self, dt):
        """Build the C++ updater and its reactions after every check has passed.

        dt (float): the integrator timestep the probabilities are built with.
        """
        self._hold(self.nlist)
        self._hold(self.thermo)
        if isinstance(self._simulation.device,hoomd.device.CPU):
            cls = _dybond.DyBondUpdaterGPU
            self.nlist._cpp_obj.setStorageMode(
                                _md.NeighborList.storageMode.half)
        elif isinstance(self._simulation.device,hoomd.device.GPU):
            cls = _dybond.DyBondUpdaterGPU
            self.nlist._cpp_obj.setStorageMode(
                                _md.NeighborList.storageMode.full)
        self._cpp_obj = cls(self._simulation.state._cpp_sys_def,
                                                self.trigger,
                                                self.nlist._cpp_obj, 
                                                self.thermo._cpp_obj);
        for bond in self.dybonds:
            bond._set_time(period = self.period,dt = dt,nearestNeighbor=self.nearestNeighbor,allPairs=self.allPairs)
            bond._attach(self._simulation)
            self._held.append(bond.bond)    # the reaction attached its bond force
            bond._attached_params = dict(bond.bond.params[self._bond_type_name(bond)])
            self._cpp_obj.addDyBond(bond._cpp_obj)
            for (typeA, typeB) in bond.names:
                try:
                    current_rcut = self.nlist.r_cut.get((typeA, typeB), 0.0)
                    if current_rcut is None or current_rcut is False:
                        current_rcut = 0.0
                except Exception:
                    current_rcut = 0.0
                self.nlist.r_cut[typeA, typeB] = max(float(current_rcut), float(bond.rmax))
        self._apply_temperature_source(self._use_set_temperature)
        self._checked_dt = dt
        self._apply_dt_source()
        self._cpp_obj.configure()
