# SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's Monte Carlo membrane barostat (NvMonteCarloMembraneBarostat).

A drop-in for openmm.MonteCarloMembraneBarostat: same moves, acceptance criterion
(with the surface-tension term), per-axis move-size adaptation and modes. As for the
isotropic barostat (test_nv_barostat.py), the tests pin down what it does differently
-- per-axis atom-parallel scaling, energies without kinetic energy, forces fused into
the energy passes, whole-step graph eligibility -- plus the modes' guarantees and the
guard rails. Same TIP3P water box as test_npt.py.
"""
import os

import numpy as np
import pytest

import openmm as mm
import openmm.unit as unit

from conftest import replace_nonbonded
from test_npt import _build_water, NM  # noqa: F401
from test_nv_barostat import _frozen_integrator, _molecule_table, _positions

SAFETY = 1.35
PRESSURE_BAR = 1.0
TEMP_K = 300.0
MB = mm.MonteCarloMembraneBarostat


def _box(ctx):
    a, b, c = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(NM)
    return np.array([a[0], b[1], c[2]], dtype=np.float64)


def _membrane_context(*, kind="nv", xymode=MB.XYIsotropic, zmode=MB.ZFixed, tension=0.0, frequency=20,
                      seed=777, dt_ps=0.002, frozen=False, nv_integrator=False, precision="mixed"):
    """Water box with one membrane barostat: ours (kind='nv') or OpenMM's (kind='stock')."""
    import nv_openmm_plugin as nv
    os.environ["CUPO_PLUGIN_CUDA_GRAPH"] = "1"
    system, pos = _build_water()
    replace_nonbonded(system, npt_box_safety_factor=SAFETY)
    args = (PRESSURE_BAR * unit.bar, tension * unit.bar * unit.nanometer, TEMP_K * unit.kelvin, xymode, zmode)
    if kind == "nv":
        baro = nv.MonteCarloMembraneBarostat(*args, frequency=frequency, seed=seed)
    else:
        baro = mm.MonteCarloMembraneBarostat(*args, frequency)
        baro.setRandomNumberSeed(seed)
    system.addForce(baro)
    if frozen:
        integ = _frozen_integrator()
    elif nv_integrator:
        for k in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(k), mm.CMMotionRemover):
                system.removeForce(k)
        integ = nv.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, 1.0 / unit.picosecond, dt_ps * unit.picoseconds, 1)
        integ.setRandomNumberSeed(4242)
    else:
        integ = mm.LangevinMiddleIntegrator(TEMP_K * unit.kelvin, 1.0 / unit.picosecond, dt_ps * unit.picoseconds)
        integ.setRandomNumberSeed(4242)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPositions(pos * NM)
    return ctx, integ, system


def _accepted_move(ctx, integ, attempts=60):
    """Step a frozen context until the box changes; positions and boxes before and after."""
    before, box0 = _positions(ctx), _box(ctx)
    for _ in range(attempts):
        integ.step(1)
        box1 = _box(ctx)
        if not np.array_equal(box1, box0):
            return before, box0, _positions(ctx), box1
        before = _positions(ctx)
    pytest.fail(f"no move was accepted in {attempts} attempts")


# ---------------------------------------------------------------------------
# Per-axis scaling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xymode,zmode", [(MB.XYAnisotropic, MB.ZFree), (MB.XYIsotropic, MB.ZFixed),
                                          (MB.XYIsotropic, MB.ConstantVolume)])
def test_scaling_is_rigid_and_per_axis(plugin_dir, xymode, zmode):
    """On an accepted move every molecule moves rigidly and each centroid component scales
    by exactly that axis's factor (read from the box)."""
    ctx, integ, _ = _membrane_context(xymode=xymode, zmode=zmode, frequency=1, seed=31337, frozen=True)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
    mols = _molecule_table(ctx)
    found = set()
    for _ in range(4):                               # several moves, so more than one axis is seen
        before, box0, after, box1 = _accepted_move(ctx, integ)
        s = box1 / box0
        found |= {i for i in range(3) if s[i] != 1.0}
        worst_geom = worst_centroid = 0.0
        for atoms in mols:
            cb, ca = before[atoms].mean(axis=0), after[atoms].mean(axis=0)
            worst_geom = max(worst_geom, np.abs((after[atoms] - ca) - (before[atoms] - cb)).max())
            worst_centroid = max(worst_centroid, np.abs(ca - s * cb).max())
        assert worst_geom < 2e-6, f"intramolecular geometry moved by {worst_geom:.2e} nm"
        assert worst_centroid < 2e-6, f"centroid scaling off by {worst_centroid:.2e} nm (scale {s})"
    if xymode == MB.XYAnisotropic and zmode == MB.ZFree:
        assert len(found) >= 2, f"only axes {found} moved in 4 accepted moves"


def test_mode_guarantees(plugin_dir):
    """ZFixed never changes z; XYIsotropic keeps x/y; ConstantVolume keeps the volume."""
    for zmode in (MB.ZFixed, MB.ConstantVolume):
        ctx, integ, _ = _membrane_context(zmode=zmode, frequency=2, seed=99)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
        box0 = _box(ctx)
        boxes = []
        for _ in range(30):
            integ.step(20)
            boxes.append(_box(ctx))
        boxes = np.array(boxes)
        assert not np.all(boxes[:, 0] == box0[0]), "x never moved"
        np.testing.assert_allclose(boxes[:, 0] / boxes[:, 1], box0[0] / box0[1], rtol=1e-12)
        if zmode == MB.ZFixed:
            assert np.all(boxes[:, 2] == box0[2]), "z changed with ZFixed"
        else:
            np.testing.assert_allclose(boxes.prod(axis=1), box0.prod(), rtol=1e-6)
        del ctx, integ


# ---------------------------------------------------------------------------
# The ensemble
# ---------------------------------------------------------------------------

def test_equilibrium_area_matches_stock_membrane_barostat(plugin_dir):
    """Ours and OpenMM's membrane barostat sample the same area (XYIsotropic, ZFixed).

    Not move-for-move: both draw the same random stream, but the energies differ in
    rounding, so the trajectories separate. The mean area over the back half has to agree
    within the spread of the runs."""
    samples = {}
    for kind in ("nv", "stock"):
        ctx, integ, _ = _membrane_context(kind=kind, frequency=20, seed=2468)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=200)
        integ.step(2000)
        areas = []
        for _ in range(40):
            integ.step(50)
            b = _box(ctx)
            areas.append(b[0] * b[1])
        samples[kind] = np.asarray(areas)
        del ctx, integ
    nv_mean, stock_mean = samples["nv"].mean(), samples["stock"].mean()
    sem = np.hypot(samples["nv"].std(ddof=1), samples["stock"].std(ddof=1)) / np.sqrt(40)
    diff = abs(nv_mean - stock_mean)
    assert diff < max(5 * sem, 0.008 * stock_mean), (
        f"mean area {nv_mean:.4f} nm^2 (nv) vs {stock_mean:.4f} nm^2 (stock); difference {diff:.4f}, 1 sem {sem:.4f}")


def test_same_seed_reproduces_the_same_trajectory(plugin_dir):
    trace = []
    for _ in range(2):
        ctx, integ, _ = _membrane_context(frequency=10, seed=13579)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
        run = []
        for _ in range(10):
            integ.step(20)
            run.append(tuple(_box(ctx)))
        trace.append(run)
        del ctx, integ
    assert trace[0] == trace[1], f"same seed gave different box trajectories:\n  {trace[0]}\n  {trace[1]}"


def test_runs_under_the_whole_step_graph(plugin_dir):
    """With the plugin's integrator, the membrane barostat keeps the whole-step graph on."""
    ctx, integ, _ = _membrane_context(frequency=25, seed=5, nv_integrator=True)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
    ctx.setVelocitiesToTemperature(TEMP_K * unit.kelvin, 1)
    integ.step(500)
    assert integ.getWholeStepGraphCaptureCount() > 0
    assert integ.getWholeStepGraphReplayCount() > 0


# ---------------------------------------------------------------------------
# Guard rails and plumbing
# ---------------------------------------------------------------------------

def test_two_membrane_barostats_are_rejected(plugin_dir):
    import nv_openmm_plugin as nv
    system, _ = _build_water()
    replace_nonbonded(system, npt_box_safety_factor=SAFETY)
    args = (PRESSURE_BAR * unit.bar, 0.0, TEMP_K * unit.kelvin, MB.XYIsotropic, MB.ZFixed)
    system.addForce(mm.MonteCarloMembraneBarostat(*args, 25))
    system.addForce(nv.MonteCarloMembraneBarostat(*args))
    with pytest.raises(Exception, match="the System contains 2 membrane barostats"):
        mm.Context(system, _frozen_integrator(), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})


def test_frequency_zero_disables_the_barostat(plugin_dir):
    ctx, integ, _ = _membrane_context(frequency=0)
    box0 = _box(ctx)
    integ.step(200)
    assert np.array_equal(_box(ctx), box0), "the box moved with frequency=0"


def test_parameters_and_serialization(plugin_dir):
    import nv_openmm_plugin as nv
    baro = nv.MonteCarloMembraneBarostat(2.5 * unit.bar, 10.0 * unit.bar * unit.nanometer, 310 * unit.kelvin,
                                         nv.MonteCarloMembraneBarostat.XYAnisotropic,
                                         nv.MonteCarloMembraneBarostat.ConstantVolume, frequency=7, seed=11)
    assert baro.getDefaultPressure() == 2.5 * unit.bar
    assert baro.getDefaultSurfaceTension() == 10.0 * unit.bar * unit.nanometer
    assert baro.getDefaultTemperature() == 310 * unit.kelvin
    assert (baro.getXYMode(), baro.getZMode(), baro.getFrequency(), baro.getRandomNumberSeed()) == (1, 2, 7, 11)
    assert nv.MonteCarloMembraneBarostat.Pressure() == mm.MonteCarloMembraneBarostat.Pressure()
    assert nv.MonteCarloMembraneBarostat.SurfaceTension() == mm.MonteCarloMembraneBarostat.SurfaceTension()
    system = mm.System()
    system.addParticle(1.0)
    system.addForce(baro)
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    restored = copy.getForce(0)
    assert type(restored).__name__ == "MonteCarloMembraneBarostat"
    assert (restored.getXYMode(), restored.getZMode(), restored.getFrequency(),
            restored.getRandomNumberSeed()) == (1, 2, 7, 11)
    assert restored.getDefaultSurfaceTension() == 10.0 * unit.bar * unit.nanometer
