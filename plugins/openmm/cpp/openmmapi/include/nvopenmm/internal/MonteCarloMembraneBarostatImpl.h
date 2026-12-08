// The Impl's interface follows OpenMM
// openmmapi/include/openmm/internal/MonteCarloMembraneBarostatImpl.h:
// Copyright (c) 2010-2025 Stanford University and the Authors.
// Author: Peter Eastman.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
// of the Software, and to permit persons to whom the Software is furnished to do
// so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
// SPDX-License-Identifier: Apache-2.0 AND MIT

#ifndef OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_IMPL_H_
#define OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_IMPL_H_

#include "nvopenmm/MonteCarloMembraneBarostat.h"
#include "nvopenmm/internal/ForceReusingBarostatImpl.h"
#include "openmm/Kernel.h"
#include <map>
#include <string>
#include <vector>

namespace NvOpenMM {

/**
 * Internal implementation of MonteCarloMembraneBarostat.
 *
 * The Monte Carlo bookkeeping (step counter, per-axis attempt/accept tallies and
 * volume scales) lives here on the host; the device work is the same kernel as
 * MonteCarloBarostat's (save / scale per axis / restore).
 */
class MonteCarloMembraneBarostatImpl : public ForceReusingBarostatImpl {
public:
    MonteCarloMembraneBarostatImpl(const MonteCarloMembraneBarostat& owner);

    void initialize(OpenMM::ContextImpl& context);

    const MonteCarloMembraneBarostat& getOwner() const {
        return owner;
    }

    /** Propose, evaluate and accept-or-reject one move of one axis (or of the XY plane). */
    void updateContextState(OpenMM::ContextImpl& context, bool& forcesInvalid);

    /** See ForceReusingBarostatImpl. */
    bool leftForcesValid() const override { return forcesValid; }

    double calcForcesAndEnergy(OpenMM::ContextImpl& context, bool includeForces,
                               bool includeEnergy, int groups) {
        return 0.0;   // a barostat moves the box; it applies no force
    }

    std::map<std::string, double> getDefaultParameters();
    std::vector<std::string> getKernelNames();

private:
    const MonteCarloMembraneBarostat& owner;
    int step;
    int numAttempted[3], numAccepted[3];
    double volumeScale[3];
    bool forcesValid = false;
    OpenMM::Kernel kernel;
};

} // namespace NvOpenMM

#endif // OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_IMPL_H_
