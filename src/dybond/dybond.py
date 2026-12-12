# Copyright (c) 2009-2016 The Regents of the University of Michigan
# This file is part of the HOOMD-blue project, released under the BSD 3-Clause License.

from hoomd.dybond import _dybond
import hoomd
from hoomd import operation
from hoomd.md import _md
from hoomd.logging import log, Loggable, modify_namespace;

__all__ = ['DyBond', 'DyBondUpdater']

class DyBond(metaclass = Loggable):
    def __init__(self,name,bond,kon,koff,rmin,rmax,nameA=None,nameB=None,
                 metropolisFlag = True,forceFlag = False,selfAvoidFlag = True,
                 r0 = 1.0):
        self.name = name
        self.bond = bond
        self.kon, self.koff = float(kon), float(koff)
        self.rmin, self.rmax = float(rmin), float(rmax)
        self.names = []
        if nameA is not None and nameB is not None:
            self[nameA,nameB]
        self.metropolisFlag = metropolisFlag
        self.forceFlag = forceFlag
        self.temperatureFlag = False
        self.selfAvoidFlag = selfAvoidFlag
        self.r0 = r0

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
                 allPairs=True):
        '''
        Creates an instance of the dybond updater.

        allPairs (bool): when True (default), every candidate pair inside
            [rmin, rmax], bonded or free, is a two-state system visited once per
            sweep in random order: a bonded pair breaks with P_off, a free pair
            whose sites are both free forms with P_on. A site with m candidate
            partners binds at m times the single-pair rate, and the sweep is
            reversible with respect to the per-pair equilibrium constants at any
            time step with k * dt * period <= 1 for every rate (larger values
            are refused at attach). When False, each free site
            proposes one partner, chosen by nearestNeighbor (nearest the rest length
            if True, else the first found).
        NOTE: Not tested for running using multiple GPU's using MPI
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
        self.specs = {}

    @property
    def dybonds(self):
        return list(dict.fromkeys(self.specs.values()))

    def __setitem__(self, key, value):
        if not isinstance(key, tuple) or len(key) != 2:
            raise KeyError("Key must be a tuple of two particle types, e.g. ('A', 'B')")
        if isinstance(value, dict):
            bond = value.get('bond')
            kon = float(value.get('kon', 1000.0))
            koff = value.get('koff', 0.0)
            rmin = float(value.get('rmin', 0.8))
            rmax = float(value.get('rmax', 1.2))
            r0 = value.get('r0', 1.0)
            metropolisFlag = value.get('metropolisFlag', True)
            forceFlag = 'force_a' in value
            selfAvoidFlag = value.get('selfAvoidFlag', True)
            bond_name = value.get('bond_typename')
            if bond_name is None:
                bond_typeid = value.get('bond_typeid')
                if bond_typeid is not None:
                    if hasattr(self, '_simulation') and self._simulation is not None:
                        bond_name = self._simulation.state.bond_types[int(bond_typeid)]
                    else:
                        bond_name = int(bond_typeid)
            if bond_name is None:
                bond_name = f"{key[0]}-{key[1]}"
            spec = DyBond(
                name=bond_name, bond=bond, kon=kon, koff=koff,
                rmin=rmin, rmax=rmax, nameA=key[0], nameB=key[1],
                metropolisFlag=metropolisFlag, forceFlag=forceFlag,
                selfAvoidFlag=selfAvoidFlag, r0=r0
            )
            if 'force_a' in value:
                spec.setForceParams(value['force_a'])
            if 'Tmelt' in value:
                spec.setTemperatureParams(
                    value['Tmelt'], value.get('alpha', 200.0),
                    value.get('kon_melt', 0.0), value.get('koff_melt', 0.0)
                )
            self.specs[key] = spec
        else:
            self.specs[key] = value

    def __getitem__(self, key):
        return self.specs[key]

    def append(self, spec):
        for (a, b) in spec.names:
            self.specs[(a, b)] = spec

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

    def _check_sweep_probabilities(self):
        '''
        Checks that every rate gives a per-sweep probability of at most one.

        The sweep uses P = k * dt * period directly as a probability, so a larger
        value saturates at one and the sampled equilibrium constant is no longer
        k_on / k_off. The high-temperature rates count when the temperature
        switch is on, since the rate in use interpolates between the two.

        Raises:
            ValueError: a rate times dt times the updater period exceeds one.
        '''
        step = self._simulation.operations.integrator.dt * self.period
        for bond in self.dybonds:
            names = ['kon', 'koff']
            if bond.temperatureFlag:
                names += ['kon_melt', 'koff_melt']
            for name in names:
                p = getattr(bond, name) * step
                if p > 1.0 + 1e-9:
                    raise ValueError(
                        f"DyBond '{bond.name}': {name} * dt * period = {p:.3g} "
                        "exceeds 1, so the per-sweep probability would saturate "
                        "and bias the equilibrium constant; shorten the updater "
                        "period or lower the rate")

    def _detach_hook(self):
        '''Releases this updater's reactive particle types.'''
        sim = getattr(self, '_simulation', None)
        if sim is not None:
            sim.__dict__.get('_dybond_reactive_types', {}).pop(id(self), None)

    def _attach_hook(self):
        self._check_sweep_probabilities()
        self._claim_reactive_types()
        # initialize the reflected c++ class
        self.nlist._attach(self._simulation)
        self.thermo._attach(self._simulation)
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
            bond._set_time(period = self.period,dt = self._simulation.operations.integrator.dt,nearestNeighbor=self.nearestNeighbor,allPairs=self.allPairs)
            bond._attach(self._simulation)
            self._cpp_obj.addDyBond(bond._cpp_obj)
            for (typeA, typeB) in bond.names:
                self.nlist.r_cut[typeA, typeB] = bond.rmax
        self._cpp_obj.configure()
