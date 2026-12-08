// Argument checks follow OpenMM openmmapi/src/MonteCarloMembraneBarostat.cpp:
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

#include "nvopenmm/MonteCarloMembraneBarostat.h"
#include "nvopenmm/internal/MonteCarloMembraneBarostatImpl.h"
#include "openmm/OpenMMException.h"

namespace NvOpenMM {

MonteCarloMembraneBarostat::MonteCarloMembraneBarostat(double defaultPressure, double defaultSurfaceTension,
                                                       double defaultTemperature, XYMode xymode, ZMode zmode,
                                                       int frequency)
    : xymode(xymode), zmode(zmode) {
    setDefaultPressure(defaultPressure);
    setDefaultSurfaceTension(defaultSurfaceTension);
    setDefaultTemperature(defaultTemperature);
    setFrequency(frequency);
    setRandomNumberSeed(0);
}

MonteCarloMembraneBarostat* MonteCarloMembraneBarostat::cast(OpenMM::Force& force) {
    return dynamic_cast<MonteCarloMembraneBarostat*>(&force);
}

// OpenMM accepts any pressure and surface tension (a membrane can be under tension or
// compression), so these are not range-checked either: a drop-in must accept every
// value the stock class accepts.
void MonteCarloMembraneBarostat::setDefaultPressure(double pressure) {
    defaultPressure = pressure;
}

void MonteCarloMembraneBarostat::setDefaultSurfaceTension(double surfaceTension) {
    defaultSurfaceTension = surfaceTension;
}

void MonteCarloMembraneBarostat::setDefaultTemperature(double temp) {
    if (temp < 0)
        throw OpenMM::OpenMMException("MonteCarloMembraneBarostat: temperature cannot be negative");
    defaultTemperature = temp;
}

void MonteCarloMembraneBarostat::setFrequency(int freq) {
    if (freq < 0)
        throw OpenMM::OpenMMException("MonteCarloMembraneBarostat: frequency cannot be negative");
    frequency = freq;
}

OpenMM::ForceImpl* MonteCarloMembraneBarostat::createImpl() const {
    return new MonteCarloMembraneBarostatImpl(*this);
}

} // namespace NvOpenMM
