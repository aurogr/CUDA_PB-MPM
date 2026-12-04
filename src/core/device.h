#pragma once

#include <string>

namespace mpm {

struct DeviceInfo {
    std::string name;
    int computeMajor = 0;
    int computeMinor = 0;
    int runtimeVersion = 0; // e.g. 13050 for CUDA 13.5
    int driverVersion = 0;  // highest CUDA version the driver supports
    size_t memoryBytes = 0;
};

// Properties of the current CUDA device.
DeviceInfo queryDevice();

// "13.5" from 13050.
std::string cudaVersionString(int version);

} // namespace mpm
