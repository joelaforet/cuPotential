#!/usr/bin/env python3
"""
Statistical check of a membrane barostat under the cuPotential plugin: the box area it samples must match
OpenMM's own implementation.

Arms (each run as independent replicates on a TIP3P water box, XYIsotropic + ZFixed, 1 bar, 300 K):
  stock        stock PME + stock LangevinMiddleIntegrator + OpenMM MonteCarloMembraneBarostat (reference)
  nv-eager     nv.NonbondedForce + nv integrator + OpenMM membrane barostat, whole-step graph off
               (CUPO_PLUGIN_WHOLE_STEP_GRAPH=0: the plugin's behaviour before stage 1)
  nv-graph     the same with the whole-step graph allowed (stage 1)
  nv-membrane  nv.NonbondedForce + nv integrator + nv.MonteCarloMembraneBarostat (stage 2; when available)

For every replicate: mean XY area over production, its standard error from block averaging, and the
barostat's acceptance count is implicit in the area trace. Arms are compared by their mean over replicates
and the standard error of that mean.

  pixi run -- python contrib/membrane_barostat/validate_area.py --arms stock nv-eager nv-graph --out area.json
"""
import argparse
import json
import os
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import nv_openmm_plugin as nv

T, P, FREQ, DT = 300.0, 1.0, 25, 0.002


def water_box(side_nm, seed):
    mod = app.Modeller(app.Topology(), [])
    ff = app.ForceField("amber14/tip3p.xml")
    mod.addSolvent(ff, boxSize=mm.Vec3(side_nm, side_nm, side_nm) * u.nanometer)
    return ff, mod


def build(arm, ff, mod):
    s = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                        constraints=app.HBonds)
    nbi = [k for k, f in enumerate(s.getForces()) if isinstance(f, mm.NonbondedForce)][0]
    s.getForce(nbi).setEwaldErrorTolerance(5e-4)
    membrane_args = (P * u.bar, 0.0, T * u.kelvin, mm.MonteCarloMembraneBarostat.XYIsotropic,
                     mm.MonteCarloMembraneBarostat.ZFixed, FREQ)
    if arm == "stock":
        s.addForce(mm.MonteCarloMembraneBarostat(*membrane_args))
        return s, mm.LangevinMiddleIntegrator(T * u.kelvin, 1 / u.picosecond, DT * u.picoseconds)
    new = nv.NonbondedForce(s.getForce(nbi))
    s.removeForce(nbi)
    s.addForce(new)
    for k in reversed(range(s.getNumForces())):
        if isinstance(s.getForce(k), mm.CMMotionRemover):
            s.removeForce(k)
    if arm == "nv-membrane":
        s.addForce(nv.MonteCarloMembraneBarostat(*membrane_args))
    else:
        s.addForce(mm.MonteCarloMembraneBarostat(*membrane_args))
    return s, nv.LangevinMiddleIntegrator(T * u.kelvin, 1 / u.picosecond, DT * u.picoseconds, 1)


def block_sem(x, nblocks=10):
    n = len(x) // nblocks
    means = np.asarray(x[: n * nblocks]).reshape(nblocks, n).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(nblocks))


def run_replicate(arm, rep, side, equil_ps, prod_ps, sample_ps):
    os.environ["CUPO_PLUGIN_WHOLE_STEP_GRAPH"] = "0" if arm == "nv-eager" else "1"
    ff, mod = water_box(side, rep)
    system, integrator = build(arm, ff, mod)
    for f in system.getForces():
        if isinstance(f, (mm.MonteCarloMembraneBarostat,)) or type(f).__name__ == "MonteCarloMembraneBarostat":
            f.setRandomNumberSeed(1000 + rep)
    integrator.setRandomNumberSeed(2000 + rep)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"))
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0)
    ctx.setVelocitiesToTemperature(T * u.kelvin, 3000 + rep)
    integrator.step(int(equil_ps / DT))
    every = int(sample_ps / DT)
    areas, lz = [], []
    start = time.perf_counter()
    for _ in range(int(prod_ps / sample_ps)):
        integrator.step(every)
        a, b, c = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        areas.append(float(a[0] * b[1]))
        lz.append(float(c[2]))
    elapsed = time.perf_counter() - start
    out = dict(arm=arm, rep=rep, n_atoms=system.getNumParticles(), mean_area_nm2=float(np.mean(areas)),
               sem_area_nm2=block_sem(areas), sd_area_nm2=float(np.std(areas)),
               lz_min=min(lz), lz_max=max(lz), ns_per_day=prod_ps * 1e-3 / (elapsed / 86400))
    if hasattr(integrator, "getWholeStepGraphReplayCount"):
        out["graph_replays"] = int(integrator.getWholeStepGraphReplayCount())
    del ctx
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=["stock", "nv-eager", "nv-graph"])
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--first_rep", type=int, default=0, help="seed index of the first replicate")
    p.add_argument("--side_nm", type=float, default=4.0)
    p.add_argument("--equil_ps", type=float, default=100.0)
    p.add_argument("--prod_ps", type=float, default=1000.0)
    p.add_argument("--sample_ps", type=float, default=0.5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for arm in a.arms:
        for rep in range(a.first_rep, a.first_rep + a.replicates):
            r = run_replicate(arm, rep, a.side_nm, a.equil_ps, a.prod_ps, a.sample_ps)
            rows.append(r)
            print(f"{arm:12s} rep {rep}: area {r['mean_area_nm2']:.4f} ± {r['sem_area_nm2']:.4f} nm^2 "
                  f"(sd {r['sd_area_nm2']:.4f}), Lz {r['lz_min']:.6f}-{r['lz_max']:.6f}, "
                  f"{r['ns_per_day']:.0f} ns/day, graph replays {r.get('graph_replays', '-')}", flush=True)
    print("\narm           mean area over replicates (nm^2)   SEM    vs stock (in combined SEM)")
    ref = None
    summary = {}
    for arm in a.arms:
        m = np.array([r["mean_area_nm2"] for r in rows if r["arm"] == arm])
        mean, sem = float(m.mean()), float(m.std(ddof=1) / np.sqrt(len(m)))
        summary[arm] = dict(mean=mean, sem=sem, reps=m.tolist())
        if ref is None:
            ref = (mean, sem)
        z = (mean - ref[0]) / np.hypot(sem, ref[1]) if arm != a.arms[0] else 0.0
        print(f"{arm:12s} {mean:12.4f} {sem:24.4f} {z:10.2f}")
    with open(a.out, "w") as fh:
        json.dump(dict(settings=vars(a), rows=rows, summary=summary), fh, indent=2)


if __name__ == "__main__":
    main()
