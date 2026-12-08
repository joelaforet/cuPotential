#!/usr/bin/env python3
"""
Speed of membrane barostats under the cuPotential plugin, against system size.

TIP3P water cubes; nv.NonbondedForce + nv.LangevinMiddleIntegrator (2 fs, COM removal every step) in
every variant, barostat attempt every --frequency steps:

  stock-eager    OpenMM MonteCarloMembraneBarostat, whole-step graph off (the plugin before stage 1)
  stock-graph    OpenMM MonteCarloMembraneBarostat, whole-step graph on   (stage 1)
  nv-membrane    nv.MonteCarloMembraneBarostat                            (stage 2)
  nv-isotropic   nv.MonteCarloBarostat: a different ensemble, the ceiling a barostat can reach

  pixi run -- python contrib/membrane_barostat/timing.py --sides 4 6 8 --out timing.json
"""
import argparse
import json
import os
import time

import openmm as mm
import openmm.app as app
import openmm.unit as u

import nv_openmm_plugin as nv

T, DT = 300.0, 0.002
VARIANTS = ["stock-eager", "stock-graph", "nv-membrane", "nv-isotropic"]


def build(side):
    mod = app.Modeller(app.Topology(), [])
    ff = app.ForceField("amber14/tip3p.xml")
    mod.addSolvent(ff, boxSize=mm.Vec3(side, side, side) * u.nanometer)
    return ff, mod


def make(variant, ff, mod, frequency):
    os.environ["CUPO_PLUGIN_WHOLE_STEP_GRAPH"] = "0" if variant == "stock-eager" else "1"
    s = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                        constraints=app.HBonds)
    i = [k for k, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    s.getForce(i).setEwaldErrorTolerance(5e-4)
    new = nv.NonbondedForce(s.getForce(i))
    s.removeForce(i)
    s.addForce(new)
    for k in reversed(range(s.getNumForces())):
        if isinstance(s.getForce(k), mm.CMMotionRemover):
            s.removeForce(k)
    args = (1 * u.bar, 0.0, T * u.kelvin, mm.MonteCarloMembraneBarostat.XYIsotropic,
            mm.MonteCarloMembraneBarostat.ZFixed)
    if variant.startswith("stock"):
        s.addForce(mm.MonteCarloMembraneBarostat(*args, frequency))
    elif variant == "nv-membrane":
        s.addForce(nv.MonteCarloMembraneBarostat(*args, frequency=frequency))
    else:
        s.addForce(nv.MonteCarloBarostat(1 * u.bar, T * u.kelvin, frequency))
    integ = nv.LangevinMiddleIntegrator(T * u.kelvin, 1 / u.picosecond, DT * u.picoseconds, 1)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"))
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0)
    ctx.setVelocitiesToTemperature(T * u.kelvin, 1)
    return s, ctx, integ


def time_it(ctx, integ, min_seconds):
    integ.step(2000)
    ctx.getState(getEnergy=True)
    steps, start = 0, time.perf_counter()
    while time.perf_counter() - start < min_seconds:
        integ.step(2000)
        ctx.getState(getEnergy=True)
        steps += 2000
    return steps * DT * 1e-3 / ((time.perf_counter() - start) / 86400)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sides", nargs="+", type=float, default=[4.0, 6.0, 8.0], help="cube edges (nm)")
    p.add_argument("--frequency", type=int, default=100)
    p.add_argument("--min_seconds", type=float, default=15.0)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for side in a.sides:
        ff, mod = build(side)
        for variant in a.variants:
            s, ctx, integ = make(variant, ff, mod, a.frequency)
            runs = [time_it(ctx, integ, a.min_seconds) for _ in range(a.repeats)]
            row = dict(side_nm=side, n_atoms=s.getNumParticles(), variant=variant, ns_per_day=runs,
                       graph_replays=int(integ.getWholeStepGraphReplayCount()))
            rows.append(row)
            print(f"{side:4.1f} nm {row['n_atoms']:7d} atoms  {variant:13s} "
                  + "  ".join(f"{r:8.1f}" for r in runs) + f" ns/day  graph replays {row['graph_replays']}", flush=True)
            del ctx, integ
    with open(a.out, "w") as fh:
        json.dump(dict(settings=vars(a), rows=rows), fh, indent=2)


if __name__ == "__main__":
    main()
