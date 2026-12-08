# Whole-step CUDA graph: which stock OpenMM forces can join

Fork branch `whole-step-allowlist` (from `main`, plugin 0.3.5). Measured on an RTX 5070 Ti Laptop GPU, 2026-12-07.

## The finding

`nv.LangevinMiddleIntegrator` captures a whole MD step (force kernels + integrator) as one CUDA graph and
replays it. It enables this only if every force in the System is on a hard-coded `typeid` allowlist
(`CudaLangevinMiddleKernel.cu`, ~line 850). Any other force, even a cheap bonded term, switches the graph off
for the whole run, every step.

Example: the same 6.3k-atom water system with nv.NonbondedForce and the plugin's integrator:

| Barostat | graph off | graph on |
|---|---|---|
| OpenMM MonteCarloMembraneBarostat | 1007 ns/day | 3558 ns/day |
| a reimplementation of it with the plugin's barostat optimizations | 1000 ns/day | 3602 ns/day |

The barostat implementation does not matter; the graph does. (We first wrote a native membrane barostat; it
matched OpenMM's ensemble but added only 1-3% once the graph was on. Archived on branch `membrane-barostat`;
not proposed.)

## Which forces are safe

Replay skips the host side of every force's `execute()`. A force is safe if that host side does no per-step
work that matters. Two independent checks:

1. **Source** (OpenMM 8.4.0): the bonded forces' `execute()` returns 0 and their work runs in the shared
   `BondedUtilities` kernel, whose per-call host work is only re-setting the force-group and box arguments;
   global parameters upload only when they change (`ComputeContext::updateGlobalParamValues`), which happens
   between `step()` calls, before the ordinary warm-up step.
2. **Test**: with `DeterministicForces`, the run that replays the graph must reproduce the run with the graph
   off **bit for bit**, at constant volume and under a barostat (box changes, graph invalidation), with a
   global parameter changed between `step()` calls. Controls (already-allowed forces) reproduce exactly.

| Force | Verdict | Evidence |
|---|---|---|
| HarmonicBond, HarmonicAngle, PeriodicTorsion, CustomExternal | already allowed | bit-identical (controls) |
| **RBTorsionForce, CMAPTorsionForce** | add | BondedUtilities; bit-identical NVT and NPT |
| **CustomBond/Angle/Torsion/CompoundBondForce** | add | BondedUtilities; bit-identical NVT and NPT |
| **CustomCentroidBondForce** | add | fixed device kernels, no downloads; bit-identical |
| **CustomHbondForce** | add | all-pairs donor x acceptor kernels, no neighbour list, no downloads; bit-identical |
| **MonteCarloMembraneBarostat, MonteCarloAnisotropicBarostat** | add | same host shape as MonteCarloBarostat; bit-identical |
| CMMotionRemover, AndersenThermostat | not proposed | all work in `updateContextState()`, which runs before every replay but only once per *batched* replay. Bit-identical with batching off, so they could be admitted with batching disabled; not proposed because the plugin integrator removes COM motion itself (CMMotionRemover is redundant, and the plugin's own tests use it as the canonical unsupported force) |
| CustomNonbondedForce, GBSAOBCForce, CustomGBForce, CustomManyParticleForce, GayBerneForce | not eligible | OpenMM cutoff neighbour lists: host-side size checks, reallocation and retries. With the graph forced on: capture errors (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`) or device faults |
| RMSDForce, OrientationRestraintForce | not eligible | per-step download + host eigendecomposition (`JAMA::Eigenvalue`) |
| CustomCVForce, ATMForce | not eligible | inner Contexts evaluated on the host every step |
| ConstantPotentialForce | not eligible | iterative charge solve with host convergence checks |
| CustomVolumeForce | not eligible | CustomCPPForce: blocking host round-trip in the pre-computation (energy-only, so harmless in practice, but not graph-safe in general) |
| RGForce | left out | source shows no host work, but the force is not run-to-run deterministic even without the graph, so the bit-identity test cannot decide |
| MonteCarloFlexibleBarostat | untested | the plugin's NonbondedForce rejects it on rectangular boxes; needs a triclinic test |
| Amoeba*, HippoNonbonded, Drude, RPMDMonteCarloBarostat | n/a | replace the electrostatics or need their own integrators |

There is no public OpenMM property that marks a force graph-safe, and admitting unknown (plugin) forces by
default would let one with per-step host work run silently wrong. Hence an explicit, tested list.

## Speed (graph off -> on, 21,384-atom water box, plugin integrator)

> **Laptop/WSL2 numbers -- likely overstated; re-measure on native Linux before quoting.** WSL2's GPU
> paravirtualization makes kernel launches expensive, which inflates anything that removes launches. On a
> Blanca A40 (native Linux), cuPotential's integrator + whole-step graph contributes x1.15-1.5 on top of its
> nonbonded force (21k-99k-atom water, single/mixed precision), against 3-4x on this laptop. Expect the gains
> below to shrink toward that range on server GPUs; the correctness results above are unaffected.

| System adds | graph off | graph on | |
|---|---|---|---|
| CMAPTorsionForce (CHARMM) | 404 | 1121 ns/day | 2.8x |
| RBTorsionForce (OPLS) | 492 | 1113 ns/day | 2.3x |
| CustomCompoundBondForce | 458 | 1097 ns/day | 2.4x |
| MonteCarloAnisotropicBarostat (every 10 steps) | 536 | 709 ns/day | 1.3x |
| MonteCarloMembraneBarostat (every 100 steps), 6k / 21k / 50k atoms | 928 / 863 / 594 | 3504 / 1791 / 900 ns/day | 3.8x / 2.1x / 1.5x |

(Constant-volume numbers were taken with batching off, so they slightly understate the gain.)

## A40 measurement (native Linux, 2026-12-08)

OsmoCoeff HP boxes (water + NaCl + harmonic restraint, `CustomExternalForce`), nv.NonbondedForce +
nv.LangevinMiddleIntegrator, OpenMM MonteCarloMembraneBarostat every 100 steps, single precision, one A40:

| Atoms | released 0.3.5 (graph off) | this branch (graph on) | gain | nv.MonteCarloBarostat (isotropic, bound) |
|---|---|---|---|---|
| 16,358 | 1896 ns/day | 2172 ns/day | +14.6% | 2085 |
| 32,718 | 1192 | 1279 | +7.3% | 1313 |
| 40,895 | 995 | 1070 | +7.5% | 1097 |
| 65,433 | 672 | 690 | +2.7% | 698 |
| 82,074 | 545 | 559 | +2.5% | 568 |

`test_whole_step_force_coverage.py` and `test_whole_step_npt.py`: 67 passed on the A40. On server GPUs the gain is
a few percent to ~15% (largest for small systems), not the multi-x seen on the WSL2 laptop.

## Other observations (not changed here)

- A stock `CustomNonbondedForce` next to `nv.NonbondedForce` faults on the device (`CudaNonbondedKernels.cu:265:
  unspecified launch failure`) with the graph off, also with the released 0.3.5 binary.
- `test_force_serialization.py::test_roundtrip_preserves_live_energies_forces_and_molecule_groups` fails
  intermittently on this GPU, also with the released binary (10/28), force mismatches ~4e-5 vs atol 1e-5.
- Packmol-style overlapping contacts get capped forces (known: NVIDIA/cuPotential#3).
