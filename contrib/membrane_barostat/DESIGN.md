# Membrane barostat for the cuPotential OpenMM plugin: design note

Fork branch `membrane-barostat`. Status: both stages implemented and validated on an RTX 5070 Ti Laptop GPU
(2026-12-07); see "Results" at the end. Open for review.

## Problem

OsmoCoeff (and any membrane or slab workflow) uses `OpenMM::MonteCarloMembraneBarostat`
(here XYIsotropic + ZFixed, zero surface tension). With cuPotential's NonbondedForce and integrator, the
stock membrane barostat works but costs a lot: on 16k-82k-atom boxes, replacing it with
`nv.MonteCarloBarostat` (isotropic, a different ensemble, timing only) is 1.3-2.3x faster
(OsmoCoeff `Benchmark/cupotential/results/2026-12-07_rtx5070ti_laptop`).

## Where the time goes (from reading the source)

1. **The whole-step CUDA graph is switched off for the entire run.**
   `CudaLangevinMiddleKernel.cu` (~line 852) enables whole-step capture only if every force is on an
   allowlist: nv NonbondedForce, HarmonicBond/Angle, PeriodicTorsion, CustomExternalForce, and
   `NvOpenMM::MonteCarloBarostat` or `OpenMM::MonteCarloBarostat`. `OpenMM::MonteCarloMembraneBarostat`
   is not on it, so every step, not only barostat steps, takes the per-step launch path.
   The graph loop itself is barostat-agnostic: it detects an attempted move because the force count
   changed during `updateContextState()`, runs that step on the ordinary path, and replays the graph on
   all other steps.
2. **On barostat steps, OpenMM's membrane barostat repeats the three costs the nv isotropic barostat
   removed:**
   - energies through `getState(State::Energy)`, which also computes a discarded kinetic energy;
   - per-molecule coordinate scaling (one thread per molecule);
   - `forcesInvalid = true` on accept, a third force evaluation (nv's fuses forces into the two energy
     passes and reports `leftForcesValid()` to the integrator).

## Plan

### Stage 1: let the stock membrane barostat run under the whole-step graph (small)

- Add `typeid(OpenMM::MonteCarloMembraneBarostat)` to the `barostat` test in the allowlist.
- Nothing else should be needed: the loop already handles a barostat whose accept path invalidates forces
  (`ordinaryAfterUpdate()` recomputes when the barostat is not the fusing nv one), and box changes are
  detected per attempted move.
- To check: `MonteCarloAnisotropicBarostat` is structurally the same and could be added at the same time,
  but OsmoCoeff does not need it; leave it out unless tests cover it.

Expected: most of the gap on non-barostat steps (99 of every 100 at frequency 100).

### Stage 2: native `NvOpenMM::MonteCarloMembraneBarostat`

Drop-in for `OpenMM::MonteCarloMembraneBarostat`, as `NvOpenMM::MonteCarloBarostat` is for the isotropic one.

| Piece | File(s) | Content |
|---|---|---|
| Public class | `cpp/openmmapi/include/nvopenmm/MonteCarloMembraneBarostat.h`, `src/MonteCarloMembraneBarostat.cpp` | Same constructor, XYMode/ZMode enums, getters/setters, seed and the same parameter names (`MonteCarloPressure`, `MonteCarloSurfaceTension`, `MonteCarloTemperature`) as OpenMM's |
| Move logic | `internal/MonteCarloMembraneBarostatImpl.h`, `src/MonteCarloMembraneBarostatImpl.cpp` | OpenMM 8.4's membrane move (axis choice, per-axis volume scales and adaptation, w = dE + P dV - gamma dA - N kT ln(V'/V)), done the nv way: energies through `ContextImpl::calcForcesAndEnergy(true, true, groups)`, full snapshot/restore, `forcesValid` |
| Scaling kernel | `platforms/cuda/src/barostat/CudaBarostatKernel.{cu,hpp}`, `Kernels.h` | `scaleCoordinates(context, sx, sy, sz)`: the centroid kernels take a float3 `scale - 1` instead of a float. The isotropic call passes the same value three times (bitwise identical to today) |
| Integrator | `CudaLangevinMiddleKernel.cu` | allowlist entry; `fusingBarostat` found through a small interface (`leftForcesValid()`) that both nv barostat Impls implement, instead of `dynamic_cast<const MonteCarloBarostatImpl*>` |
| Duplicate-barostat check | both Impls | count every MonteCarlo*Barostat (stock and nv) since they share parameter names |
| Serialization | `src/DynamicsSerializationProxies.cpp` | `NvMonteCarloMembraneBarostat` proxy |
| Python | `cpp/swig/NvPlugin.i`, `python/nv_openmm_plugin/{__init__,_force_cast,_units}.py` | class, cast, unit-aware factory `nv.MonteCarloMembraneBarostat(...)` mirroring `nv.MonteCarloBarostat` |
| Tests | `plugins/openmm/tests/test_nv_membrane_barostat.py` | below |

Scope: all OpenMM modes (XYIsotropic/XYAnisotropic x ZFree/ZFixed/ConstantVolume) and surface tension, since
the move logic is shared; OsmoCoeff's mode tested hardest. `computeCurrentPressure` is out of scope (the nv
isotropic barostat does not provide it either).

Same RNG as stock (`SimTKOpenMMUtilities`, seeded from the owner): with identical seeds, stock and nv draw
the same random numbers, so early moves can be compared one-to-one until the energies' rounding differences
flip a decision.

### Open questions to settle while implementing

- Does any cuPotential component assume isotropic box changes? (NonbondedForce mesh re-planning and the
  1.15x box-safety headroom: XY can grow while Z is fixed.) Read before Stage 2.
- Is the stock membrane barostat's `saveCoordinates`/`restoreCoordinates` (positions only) enough under the
  whole-step path when the trial evaluation reorders atoms? The stock isotropic barostat is already allowed
  with the same pair, so presumably yes; covered by the Stage 1 tests.

## Validation

1. Stage 1: whole-step graph actually captured with the stock membrane barostat
   (`getWholeStepGraphCaptureCount()`), and the area distribution unchanged against the eager path.
2. Stage 2, deterministic: one move by hand at a fixed configuration, same scale factors as stock, energies
   and w within PME accuracy; Z exactly unchanged in ZFixed; volume exactly conserved in ConstantVolume.
3. Stage 2, statistical: mean area (XY modes), box lengths and volume match OpenMM's membrane barostat
   within statistical error on pure water and an OsmoCoeff HP box; acceptance rates comparable.
4. Existing tests (`test_nv_barostat.py`, `test_barostat_checkpoint.py`, whole-step graph tests) still pass,
   and the isotropic barostat is bitwise unchanged.
5. Speed: `timing.py` variants for stock membrane (eager), stock membrane (Stage 1), nv membrane (Stage 2).

## Results (2026-12-07, RTX 5070 Ti Laptop GPU, mixed/single precision, TIP3P water)

### Correctness

`validate_area.py`, 4.0 nm water box, XYIsotropic + ZFixed, 1 bar, 300 K, barostat every 25 steps, 100 ps
equilibration + 1 ns production per replicate:

| Arm | Replicates | Mean area (nm^2) | vs stock OpenMM | Area SD | ns/day |
|---|---|---|---|---|---|
| stock OpenMM (PME, integrator, membrane barostat) | 4 | 15.9145 +/- 0.0033 | | 0.098 | 536 |
| plugin + OpenMM membrane barostat, graph off (before) | 4 | 15.9150 +/- 0.0026 | +0.13 sigma | 0.097 | 873 |
| plugin + OpenMM membrane barostat, graph on (stage 1) | 12 | 15.9121 +/- 0.0012 | -0.68 sigma | 0.097 | 2417 |
| plugin + nv.MonteCarloMembraneBarostat (stage 2) | 12 | 15.9137 +/- 0.0019 | -0.21 sigma | 0.098 | 2558 |

All pairs agree within 0.7 sigma (largest difference 0.015% of the area); Lz stayed exactly 4.000000 nm in every
run. Tests: `test_nv_membrane_barostat.py` 10/10; NVIDIA's barostat, barostat-checkpoint, whole-step graph/NPT,
integrator and fused-integrator tests pass. `test_force_serialization.py::test_roundtrip_preserves_live_energies_
forces_and_molecule_groups` fails intermittently on this GPU with and without these changes (release 0.3.5 binary:
10/28 failures; this branch: 6/28), force mismatches ~4e-5 against atol 1e-5; unrelated to barostats.

### Speed (`timing.py`, barostat every 100 steps, nv integrator with COM removal every step)

| Atoms | stock, graph off | stage 1 | stage 2 | nv isotropic (ceiling) |
|---|---|---|---|---|
| 6,282 | 928 | 3504 (3.8x) | 3622 (3.9x) | 3594 |
| 21,384 | 863 | 1791 (2.1x) | 1834 (2.1x) | 1836 |
| 50,442 | 594 | 900 (1.5x) | 906 (1.5x) | 909 |

Stage 2 reaches the isotropic barostat's speed. Stage 1 alone recovers 97-99% of it: the cost was the
whole-step graph being disabled, not the barostat's own work. Stage 2 adds 1-3% at frequency 100 (about 6% at
frequency 25).
