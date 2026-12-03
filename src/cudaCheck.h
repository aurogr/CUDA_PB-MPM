#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace mpm::detail {

inline void cudaCheck(cudaError_t err, const char* expr, const char* file, int line)
{
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "[CUDA] %s failed at %s:%d: %s (%s)\n",
        expr, file, line, cudaGetErrorString(err), cudaGetErrorName(err));
    std::fflush(stderr);
    std::abort();
}

} // namespace mpm::detail

// Checks the result of a CUDA runtime call and aborts with a message on failure.
#define CUDA_CHECK(call) ::mpm::detail::cudaCheck((call), #call, __FILE__, __LINE__)

// Checks the most recent kernel launch. Debug builds also synchronize so that
// errors raised while the kernel runs are reported at the launch site.
#ifdef NDEBUG
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())
#else
#define CUDA_CHECK_LAUNCH()                  \
    do {                                     \
        CUDA_CHECK(cudaGetLastError());      \
        CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
#endif

// Frees device memory if allocated and resets the pointer, so freeing twice is harmless.
template <typename T>
inline void cudaFreeAndReset(T*& ptr)
{
    if (ptr == nullptr) return;
    CUDA_CHECK(cudaFree(ptr));
    ptr = nullptr;
}
