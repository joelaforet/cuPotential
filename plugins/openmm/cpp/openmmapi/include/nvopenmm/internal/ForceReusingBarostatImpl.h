// SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
// SPDX-License-Identifier: Apache-2.0

#ifndef OPENMM_NV_FORCE_REUSING_BAROSTAT_IMPL_H_
#define OPENMM_NV_FORCE_REUSING_BAROSTAT_IMPL_H_

#include "openmm/internal/ForceImpl.h"

namespace NvOpenMM {

/**
 * A barostat ForceImpl whose Monte Carlo move can leave the force buffer valid for the
 * configuration it kept, so the integrator may skip its own force evaluation.
 *
 * Both of this plugin's barostats (MonteCarloBarostat and MonteCarloMembraneBarostat)
 * evaluate their two Metropolis energies with includeForces; one of the two passes is
 * always at the kept configuration (the trial pass on accept, the snapshot restored on
 * reject). LangevinMiddleIntegrator asks this interface instead of naming a class, so a
 * new barostat only has to implement it.
 */
class ForceReusingBarostatImpl : public OpenMM::ForceImpl {
public:
    /** True when the move just finished left forces valid for the kept configuration;
     *  false on every step without a move. */
    virtual bool leftForcesValid() const = 0;
};

} // namespace NvOpenMM

#endif // OPENMM_NV_FORCE_REUSING_BAROSTAT_IMPL_H_
