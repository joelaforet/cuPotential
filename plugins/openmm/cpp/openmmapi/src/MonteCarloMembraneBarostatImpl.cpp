// The Monte Carlo moves, their acceptance test and the per-axis move-size adaptation
// follow OpenMM openmmapi/src/MonteCarloMembraneBarostatImpl.cpp (8.4.0):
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
// How a move is executed (energies without kinetic energy, forces fused into both
// energy passes, full snapshot and restore) follows nvopenmm's MonteCarloBarostatImpl.cpp:
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "nvopenmm/internal/MonteCarloMembraneBarostatImpl.h"
#include "nvopenmm/Kernels.h"
#include "openmm/Integrator.h"
#include "openmm/MonteCarloMembraneBarostat.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/Vec3.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/SimTKOpenMMRealType.h"   // BOLTZ, AVOGADRO
#include "openmm/reference/SimTKOpenMMUtilities.h"  // the RNG stock barostats draw from
#include <algorithm>
#include <cmath>
#include <sstream>

namespace NvOpenMM {
using std::string;
using std::vector;

MonteCarloMembraneBarostatImpl::MonteCarloMembraneBarostatImpl(const MonteCarloMembraneBarostat& owner)
    : owner(owner), step(0) {
    for (int i = 0; i < 3; i++) {
        numAttempted[i] = 0;
        numAccepted[i] = 0;
        volumeScale[i] = 0.0;
    }
}

void MonteCarloMembraneBarostatImpl::initialize(OpenMM::ContextImpl& context) {
    if (!context.getSystem().usesPeriodicBoundaryConditions())
        throw OpenMM::OpenMMException("MonteCarloMembraneBarostat: a barostat cannot be used with a "
                                      "non-periodic system");

    // The parameter names are OpenMM's membrane barostat's, so two membrane barostats
    // (ours and/or stock) would share -- and fight over -- one set of parameters and each
    // propose their own moves. (The isotropic barostats use different names.)
    const OpenMM::System& system = context.getSystem();
    int nMembrane = 0;
    for (int i = 0; i < system.getNumForces(); i++) {
        const OpenMM::Force& f = system.getForce(i);
        if (dynamic_cast<const MonteCarloMembraneBarostat*>(&f) != NULL ||
            dynamic_cast<const OpenMM::MonteCarloMembraneBarostat*>(&f) != NULL)
            nMembrane++;
    }
    if (nMembrane > 1) {
        std::stringstream msg;
        msg << "MonteCarloMembraneBarostat: the System contains " << nMembrane
            << " membrane barostats. They share the '" << MonteCarloMembraneBarostat::Pressure() << "', '"
            << MonteCarloMembraneBarostat::SurfaceTension() << "' and '" << MonteCarloMembraneBarostat::Temperature()
            << "' parameters and would each propose independent moves. Remove all but one.";
        throw OpenMM::OpenMMException(msg.str());
    }

    kernel = context.getPlatform().createKernel(ApplyMonteCarloBarostatKernel::Name(), context);
    kernel.getAs<ApplyMonteCarloBarostatKernel>().initialize(system, owner);

    // Same starting move size (1% of the volume, per axis) and adaptation as stock.
    OpenMM::Vec3 box[3];
    context.getPeriodicBoxVectors(box[0], box[1], box[2]);
    const double volume = box[0][0] * box[1][1] * box[2][2];
    for (int i = 0; i < 3; i++) {
        volumeScale[i] = 0.01 * volume;
        numAttempted[i] = 0;
        numAccepted[i] = 0;
    }
    OpenMM::SimTKOpenMMUtilities::setRandomNumberSeed(owner.getRandomNumberSeed());
}

void MonteCarloMembraneBarostatImpl::updateContextState(OpenMM::ContextImpl& context, bool& forcesInvalid) {
    forcesValid = false;          // cleared on EVERY step, including the ones that return early
    if (++step < owner.getFrequency() || owner.getFrequency() == 0)
        return;
    step = 0;

    // Energy (and forces) of the current configuration, without the kinetic energy
    // getState(State::Energy) would also compute. The force groups are the integrator's,
    // so the forces computed here are the ones it would compute itself.
    const int groups = context.getIntegrator().getIntegrationForceGroups();
    const double initialEnergy = context.calcForcesAndEnergy(true, true, groups);
    const double pressure = context.getParameter(MonteCarloMembraneBarostat::Pressure()) * (AVOGADRO * 1e-25);
    const double tension = context.getParameter(MonteCarloMembraneBarostat::SurfaceTension()) * (AVOGADRO * 1e-25);

    // Choose the axis to move, exactly as stock does (including the redraws when Z is
    // not free), so that with the same seed the same random numbers go to the same use.
    int axis;
    while (true) {
        const double rnd = OpenMM::SimTKOpenMMUtilities::getUniformlyDistributedRandomNumber() * 3.0;
        if (rnd < 1.0) {
            axis = 0;
            break;
        }
        else if (rnd < 2.0) {
            axis = (owner.getXYMode() == MonteCarloMembraneBarostat::XYIsotropic ? 0 : 1);
            break;
        }
        else if (owner.getZMode() == MonteCarloMembraneBarostat::ZFree) {
            axis = 2;
            break;
        }
    }

    // The trial box.
    OpenMM::Vec3 box[3];
    context.getPeriodicBoxVectors(box[0], box[1], box[2]);
    const double volume = box[0][0] * box[1][1] * box[2][2];
    double deltaVolume =
        volumeScale[axis] * 2 * (OpenMM::SimTKOpenMMUtilities::getUniformlyDistributedRandomNumber() - 0.5);
    double newVolume = volume + deltaVolume;
    OpenMM::Vec3 lengthScale(1.0, 1.0, 1.0);
    if ((axis == 0 || axis == 1) && owner.getXYMode() == MonteCarloMembraneBarostat::XYIsotropic)
        lengthScale[0] = lengthScale[1] = std::sqrt(newVolume / volume);
    else
        lengthScale[axis] = newVolume / volume;
    if (owner.getZMode() == MonteCarloMembraneBarostat::ConstantVolume) {
        lengthScale[2] = 1.0 / (lengthScale[0] * lengthScale[1]);
        newVolume = volume;
        deltaVolume = 0;
    }
    const double deltaArea = box[0][0] * lengthScale[0] * box[1][1] * lengthScale[1] - box[0][0] * box[1][1];

    // Snapshot more than the scaling touches (positions): the trial evaluation may
    // reorder atoms, which permutes velocities and forces too.
    kernel.getAs<ApplyMonteCarloBarostatKernel>().saveState(context);

    // Component j of every box vector scales with axis j, as stock does (this keeps a
    // reduced triclinic box reduced).
    context.setPeriodicBoxVectors(
        OpenMM::Vec3(box[0][0] * lengthScale[0], box[0][1] * lengthScale[1], box[0][2] * lengthScale[2]),
        OpenMM::Vec3(box[1][0] * lengthScale[0], box[1][1] * lengthScale[1], box[1][2] * lengthScale[2]),
        OpenMM::Vec3(box[2][0] * lengthScale[0], box[2][1] * lengthScale[1], box[2][2] * lengthScale[2]));
    kernel.getAs<ApplyMonteCarloBarostatKernel>().scaleCoordinates(context, lengthScale[0], lengthScale[1],
                                                                   lengthScale[2]);

    // Energy (and forces) of the trial configuration.
    const double finalEnergy = context.calcForcesAndEnergy(true, true, groups);
    const double kT = BOLTZ * context.getParameter(MonteCarloMembraneBarostat::Temperature());
    const double w = finalEnergy - initialEnergy + pressure * deltaVolume - tension * deltaArea
                     - context.getMolecules().size() * kT * std::log(newVolume / volume);
    const bool reject =
        (w > 0 && OpenMM::SimTKOpenMMUtilities::getUniformlyDistributedRandomNumber() > std::exp(-w / kT));
    if (reject) {
        context.setPeriodicBoxVectors(box[0], box[1], box[2]);
        kernel.getAs<ApplyMonteCarloBarostatKernel>().restoreState(context);
    }
    else {
        // The trial pass computed the forces at the new box: nothing to invalidate.
        numAccepted[axis]++;
    }
    numAttempted[axis]++;
    forcesValid = true;           // either branch leaves forces for the configuration kept

    // Per-axis adaptation toward a 25-75% acceptance band, as stock.
    if (numAttempted[axis] >= 10) {
        if (numAccepted[axis] < 0.25 * numAttempted[axis]) {
            volumeScale[axis] /= 1.1;
            numAttempted[axis] = 0;
            numAccepted[axis] = 0;
        }
        else if (numAccepted[axis] > 0.75 * numAttempted[axis]) {
            volumeScale[axis] = std::min(volumeScale[axis] * 1.1, volume * 0.3);
            numAttempted[axis] = 0;
            numAccepted[axis] = 0;
        }
    }
}

std::map<string, double> MonteCarloMembraneBarostatImpl::getDefaultParameters() {
    return {{MonteCarloMembraneBarostat::Pressure(), getOwner().getDefaultPressure()},
            {MonteCarloMembraneBarostat::SurfaceTension(), getOwner().getDefaultSurfaceTension()},
            {MonteCarloMembraneBarostat::Temperature(), getOwner().getDefaultTemperature()}};
}

vector<string> MonteCarloMembraneBarostatImpl::getKernelNames() {
    return {ApplyMonteCarloBarostatKernel::Name()};
}

} // namespace NvOpenMM
