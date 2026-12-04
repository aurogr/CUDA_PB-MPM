#include "core/device.h"

#include <cuda_runtime.h>

#include "core/cudaCheck.h"

namespace mpm {

DeviceInfo queryDevice()
{
    DeviceInfo info;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    info.name = prop.name;
    info.computeMajor = prop.major;
    info.computeMinor = prop.minor;
    info.memoryBytes = prop.totalGlobalMem;
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtimeVersion));
    CUDA_CHECK(cudaDriverGetVersion(&info.driverVersion));
    return info;
}

std::string cudaVersionString(int version)
{
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

} // namespace mpm
