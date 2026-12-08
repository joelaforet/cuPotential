# SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
# SPDX-License-Identifier: Apache-2.0

"""Which stock OpenMM forces may share a System with the whole-step CUDA graph.

LangevinMiddleIntegrator captures a whole step once and replays it, skipping the
host side of every force's execute(). It therefore admits only forces whose
execute() has no per-step host work (see the allowlist in
CudaLangevinMiddleKernel.cu). For each admitted force the check is the strongest
available: with deterministic forces, a run that replays the graph must reproduce
the same run with the graph switched off BIT FOR BIT -- at constant volume (where
replays are batched) and under a barostat (where the
graph is discarded whenever a box-dependent force sees the box change).

Forces that need OpenMM's cutoff neighbour list or do host work every step must
keep the ordinary path; the last test pins that down.
"""
import math
import os

import numpy as np
import pytest

import openmm as mm
import openmm.app as app
import openmm.unit as unit

T = 300.0
SIDE = 3.2


def _water():
    mod = app.Modeller(app.Topology(), [])
    ff = app.ForceField("amber14/tip3p.xml")
    mod.addSolvent(ff, boxSize=mm.Vec3(SIDE, SIDE, SIDE) * unit.nanometer)
    return ff, mod


FF, MOD = None, None
POS0 = OXY = WATERS = None


def _setup():
    global FF, MOD, POS0, OXY, WATERS
    if FF is None:
        FF, MOD = _water()
        POS0 = np.array(MOD.positions.value_in_unit(unit.nanometer))
        OXY = [a.index for a in MOD.topology.atoms() if a.element.symbol == "O"]
        WATERS = [[a.index for a in r.atoms()] for r in MOD.topology.residues()]


def _dist(i, j):
    return float(np.linalg.norm(POS0[i] - POS0[j]))


def _angle(i, j, k):
    a, b = POS0[i] - POS0[j], POS0[k] - POS0[j]
    return float(np.arccos(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)))


def _quads(n=30):
    return [tuple(OXY[4 * q + i] for i in range(4)) for q in range(n)]


def _force(name):
    """A weakly coupled instance of each force on the water box."""
    if name == "HarmonicBondForce":
        f = mm.HarmonicBondForce()
        for a, b, *_ in _quads():
            f.addBond(a, b, _dist(a, b), 50.0)
    elif name == "RBTorsionForce":
        f = mm.RBTorsionForce()
        for q in _quads():
            f.addTorsion(*q, 0.5, 0.2, -0.1, 0.05, 0.0, 0.0)
    elif name == "CMAPTorsionForce":
        f = mm.CMAPTorsionForce()
        n = 24
        m = f.addMap(n, [0.5 * math.cos(2 * math.pi * i / n) * math.sin(2 * math.pi * j / n)
                         for i in range(n) for j in range(n)])
        qs = _quads(60)
        for q in range(30):
            a, b = qs[2 * q], qs[2 * q + 1]
            f.addTorsion(m, *a, a[1], a[2], a[3], b[0])
    elif name == "CustomBondForce":
        f = mm.CustomBondForce("0.5*kb*(r-r0)^2")
        f.addGlobalParameter("kb", 50.0)
        f.addPerBondParameter("r0")
        for a, b, *_ in _quads():
            f.addBond(a, b, [_dist(a, b)])
    elif name == "CustomAngleForce":
        f = mm.CustomAngleForce("0.5*ka*(theta-t0)^2")
        f.addGlobalParameter("ka", 5.0)
        f.addPerAngleParameter("t0")
        for a, b, c, _ in _quads():
            f.addAngle(a, b, c, [_angle(a, b, c)])
    elif name == "CustomTorsionForce":
        f = mm.CustomTorsionForce("kt*(1+cos(2*theta))")
        f.addGlobalParameter("kt", 1.0)
        for q in _quads():
            f.addTorsion(*q, [])
    elif name == "CustomCompoundBondForce":
        f = mm.CustomCompoundBondForce(4, "kc*(distance(p1,p2)-d0)^2 + 0.1*kc*cos(dihedral(p1,p2,p3,p4))")
        f.addGlobalParameter("kc", 20.0)
        f.addPerBondParameter("d0")
        for q in _quads():
            f.addBond(list(q), [_dist(q[0], q[1])])
    elif name == "CustomCentroidBondForce":
        f = mm.CustomCentroidBondForce(2, "0.5*kg*(distance(g1,g2)-d0)^2")
        f.addGlobalParameter("kg", 20.0)
        f.addPerBondParameter("d0")
        for w in range(0, 60, 4):
            ga, gb = WATERS[w] + WATERS[w + 1], WATERS[w + 2] + WATERS[w + 3]
            f.addBond([f.addGroup(ga), f.addGroup(gb)],
                      [float(np.linalg.norm(POS0[ga].mean(0) - POS0[gb].mean(0)))])
    elif name == "CustomHbondForce":
        f = mm.CustomHbondForce("0.01*cos(angle(d1,d2,a1))*exp(-distance(d1,a1))")
        f.setNonbondedMethod(mm.CustomHbondForce.CutoffPeriodic)
        f.setCutoffDistance(0.9)
        for w in WATERS[:150]:
            f.addDonor(w[0], w[1], -1, [])
            f.addAcceptor(w[0], -1, -1, [])
    elif name == "CMMotionRemover":
        f = mm.CMMotionRemover(1)
    elif name == "AndersenThermostat":
        f = mm.AndersenThermostat(T * unit.kelvin, 1.0 / unit.picosecond)
        f.setRandomNumberSeed(55)
    elif name == "MonteCarloMembraneBarostat":
        f = mm.MonteCarloMembraneBarostat(1 * unit.bar, 0.0, T * unit.kelvin, mm.MonteCarloMembraneBarostat.XYIsotropic,
                                          mm.MonteCarloMembraneBarostat.ZFixed, 10)
        f.setRandomNumberSeed(9)
    elif name == "MonteCarloAnisotropicBarostat":
        f = mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1) * unit.bar, T * unit.kelvin, True, True, True, 10)
        f.setRandomNumberSeed(9)
    elif name == "CustomNonbondedForce":
        f = mm.CustomNonbondedForce("0.01*((0.3/r)^12-(0.3/r)^6)")
        f.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        f.setCutoffDistance(0.9)
        for _ in range(MOD.topology.getNumAtoms()):
            f.addParticle([])
        for w in WATERS:
            f.addExclusion(w[0], w[1]); f.addExclusion(w[0], w[2]); f.addExclusion(w[1], w[2])
    elif name == "RGForce":
        f = mm.RGForce(OXY[:60])
    elif name == "RMSDForce":
        f = mm.RMSDForce(POS0, OXY[:60])
    elif name == "CustomCVForce":
        f = mm.CustomCVForce("0.5*20*(d-1)^2")
        inner = mm.CustomBondForce("r")
        inner.addBond(OXY[0], OXY[1])
        f.addCollectiveVariable("d", inner)
    else:
        raise KeyError(name)
    return f


def _run(name, npt, graph, steps=1200, chunk=400):
    import nv_openmm_plugin as nv
    _setup()
    os.environ["CUPO_PLUGIN_WHOLE_STEP_GRAPH"] = "1" if graph else "0"
    system = FF.createSystem(MOD.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                             constraints=app.HBonds)
    i = [k for k, f in enumerate(system.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    system.getForce(i).setEwaldErrorTolerance(5e-4)
    converted = nv.NonbondedForce(system.getForce(i))
    system.removeForce(i)
    system.addForce(converted)
    for k in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(k), mm.CMMotionRemover):
            system.removeForce(k)
    force = _force(name)
    if npt and hasattr(force, "setUsesPeriodicBoundaryConditions"):
        force.setUsesPeriodicBoundaryConditions(True)
    system.addForce(force)
    if npt and not name.startswith("MonteCarlo"):
        baro = mm.MonteCarloBarostat(1 * unit.bar, T * unit.kelvin, 10)
        baro.setRandomNumberSeed(9)
        system.addForce(baro)
    integ = nv.LangevinMiddleIntegrator(T * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds,
                                        0 if name == "CMMotionRemover" else 1)
    integ.setRandomNumberSeed(777)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": "mixed", "DeterministicForces": "true"})
    ctx.setPositions(MOD.positions)
    ctx.setVelocitiesToTemperature(T * unit.kelvin, 4321)
    for _ in range(steps // chunk):
        integ.step(chunk)
        for p in ("kb", "ka", "kt", "kc", "kg"):          # a host-side change between step() calls
            if p in ctx.getParameters():
                ctx.setParameter(p, ctx.getParameter(p) * 1.01)
    state = ctx.getState(getPositions=True, enforcePeriodicBox=False)
    out = (state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
           np.array(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)),
           integ.getWholeStepGraphReplayCount())
    del ctx, integ
    return out


ADMITTED = ["HarmonicBondForce", "RBTorsionForce", "CMAPTorsionForce", "CustomBondForce", "CustomAngleForce",
            "CustomTorsionForce", "CustomCompoundBondForce", "CustomCentroidBondForce", "CustomHbondForce"]


@pytest.mark.parametrize("npt", [False, True], ids=["NVT", "NPT"])
@pytest.mark.parametrize("name", ADMITTED)
def test_graph_replay_reproduces_the_eager_run(plugin_dir, name, npt):
    eager_pos, eager_box, _ = _run(name, npt, graph=False)
    graph_pos, graph_box, replays = _run(name, npt, graph=True)
    assert replays > 0, f"{name}: the whole-step graph was not used"
    np.testing.assert_array_equal(graph_box, eager_box)
    np.testing.assert_array_equal(graph_pos, eager_pos)


@pytest.mark.parametrize("name", ["MonteCarloMembraneBarostat", "MonteCarloAnisotropicBarostat"])
def test_stock_barostats_run_under_the_graph(plugin_dir, name):
    eager_pos, eager_box, _ = _run(name, True, graph=False)
    graph_pos, graph_box, replays = _run(name, True, graph=True)
    assert replays > 0, f"{name}: the whole-step graph was not used"
    assert not np.array_equal(graph_box, _run(name, True, graph=True, steps=400, chunk=400)[1]), "box never moved"
    np.testing.assert_array_equal(graph_box, eager_box)
    np.testing.assert_array_equal(graph_pos, eager_pos)


# (CustomNonbondedForce, GBSAOBCForce, CustomManyParticleForce and GayBerneForce are excluded too -- their
# cutoff neighbour lists do host-side size checks -- but a stock CustomNonbondedForce next to the plugin's
# NonbondedForce already faults without any graph in 0.3.5, so it cannot be exercised here.)
@pytest.mark.parametrize("name", ["RMSDForce", "CustomCVForce", "RGForce"])
def test_unsafe_forces_keep_the_ordinary_path(plugin_dir, name):
    _, _, replays = _run(name, False, graph=True, steps=400, chunk=400)
    assert replays == 0, f"{name} must not run under the whole-step graph"
