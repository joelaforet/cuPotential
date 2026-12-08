// The class's parameter names, modes, accessors and data members follow OpenMM
// openmmapi/include/openmm/MonteCarloMembraneBarostat.h:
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
// Structure follows nvopenmm/MonteCarloBarostat.h:
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Joseph R. Laforet Jr.
// SPDX-License-Identifier: Apache-2.0 AND MIT

#ifndef OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_H_
#define OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_H_

#include "openmm/Force.h"
#include <string>

namespace NvOpenMM {

/**
 * A Monte Carlo membrane barostat, GPU-accelerated by the Nvidia/Cupo plugin.
 *
 * A drop-in replacement for OpenMM's MonteCarloMembraneBarostat: same moves (one
 * axis or the XY plane at a time), same acceptance criterion including the
 * surface-tension term, same per-axis move-size adaptation, the same modes and the
 * same three Context parameters, so an existing script only changes the class name.
 *
 * What differs is how a move is executed, as in this plugin's MonteCarloBarostat:
 *
 *  - Energies come straight from ContextImpl::calcForcesAndEnergy instead of
 *    Context::getState(State::Energy), which also computes a kinetic energy the
 *    Metropolis test never reads.
 *  - Both energy passes also compute forces, so after accept or reject the force
 *    buffer already holds the forces of the configuration kept, and the plugin's
 *    LangevinMiddleIntegrator skips its own evaluation (stock: a third pass on accept).
 *  - Coordinates are scaled atom-parallel, with a separate factor per axis.
 *
 * Like every OpenMM barostat this subclasses Force without applying a force: the
 * ForceImpl's updateContextState is the per-step hook. It assumes the simulation runs
 * at constant temperature and needs that temperature for the acceptance test; pair
 * it with a Langevin integrator. Single and mixed precision only.
 */
class MonteCarloMembraneBarostat : public OpenMM::Force {
public:
    /** How the X and Y axes are scaled. Same values as OpenMM's enum. */
    enum XYMode {
        /** X and Y scale together, keeping their ratio. */
        XYIsotropic = 0,
        /** X and Y scale independently. */
        XYAnisotropic = 1
    };
    /** How the Z axis is treated. Same values as OpenMM's enum. */
    enum ZMode {
        /** Z scales independently of X and Y. */
        ZFree = 0,
        /** Z never changes. */
        ZFixed = 1,
        /** Z changes so that the volume stays exactly constant. */
        ConstantVolume = 2
    };
    /**
     * The name of the parameter holding the pressure (bar). The same string OpenMM's
     * MonteCarloMembraneBarostat uses, so context.setParameter() calls keep working
     * when the class is swapped. Two membrane barostats in one System are therefore a
     * configuration error, rejected at Context creation.
     */
    static const std::string& Pressure() {
        static const std::string key = "MembraneMonteCarloPressure";
        return key;
    }
    /** The parameter holding the surface tension (bar*nm). Same string as OpenMM's. */
    static const std::string& SurfaceTension() {
        static const std::string key = "MembraneMonteCarloSurfaceTension";
        return key;
    }
    /** The parameter holding the temperature (K). Same string as OpenMM's. */
    static const std::string& Temperature() {
        static const std::string key = "MembraneMonteCarloTemperature";
        return key;
    }

    /**
     * @param defaultPressure        default pressure (bar)
     * @param defaultSurfaceTension  default surface tension (bar*nm)
     * @param defaultTemperature     default temperature the system is held at (K)
     * @param xymode                 how X and Y are scaled
     * @param zmode                  how Z is treated
     * @param frequency              attempt a move every this many steps; 0 disables the barostat
     */
    MonteCarloMembraneBarostat(double defaultPressure, double defaultSurfaceTension, double defaultTemperature,
                               XYMode xymode, ZMode zmode, int frequency = 25);

    /** Borrow the plugin type from an OpenMM Force; nullptr for other types. */
    static MonteCarloMembraneBarostat* cast(OpenMM::Force& force);

    double getDefaultPressure() const {
        return defaultPressure;
    }
    /** Affects Contexts created after this call; use the Pressure() parameter for existing ones. */
    void setDefaultPressure(double pressure);

    double getDefaultSurfaceTension() const {
        return defaultSurfaceTension;
    }
    /** Affects Contexts created after this call; use the SurfaceTension() parameter for existing ones. */
    void setDefaultSurfaceTension(double surfaceTension);

    double getDefaultTemperature() const {
        return defaultTemperature;
    }
    /** Affects Contexts created after this call; use the Temperature() parameter for existing ones. */
    void setDefaultTemperature(double temp);

    int getFrequency() const {
        return frequency;
    }
    void setFrequency(int freq);

    XYMode getXYMode() const {
        return xymode;
    }
    void setXYMode(XYMode mode) {
        xymode = mode;
    }

    ZMode getZMode() const {
        return zmode;
    }
    void setZMode(ZMode mode) {
        zmode = mode;
    }

    /**
     * Random number seed. 0 (the default) draws a unique seed when a Context is
     * created. Moves draw from the same generator as OpenMM's barostats.
     */
    int getRandomNumberSeed() const {
        return randomNumberSeed;
    }
    void setRandomNumberSeed(int seed) {
        randomNumberSeed = seed;
    }

    bool usesPeriodicBoundaryConditions() const {
        return false;
    }

protected:
    OpenMM::ForceImpl* createImpl() const;

private:
    double defaultPressure, defaultSurfaceTension, defaultTemperature;
    XYMode xymode;
    ZMode zmode;
    int frequency, randomNumberSeed;
};

} // namespace NvOpenMM

#endif // OPENMM_NV_MONTE_CARLO_MEMBRANE_BAROSTAT_H_
