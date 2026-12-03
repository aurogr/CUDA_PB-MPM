#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

#include "core/cudaCheck.h"

namespace mpm {

// Owning, move-only array in device memory.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept
    {
        if (this != &o) {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }

    // Discards the contents and allocates room for count elements.
    void allocate(size_t count)
    {
        release();
        if (count == 0) return;
        CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
        size_ = count;
    }

    void release()
    {
        cudaFreeAndReset(ptr_);
        size_ = 0;
    }

    void zero() { zero(0, size_); }
    void zero(size_t offset, size_t count)
    {
        if (count) CUDA_CHECK(cudaMemset(ptr_ + offset, 0, count * sizeof(T)));
    }

    void upload(const T* src, size_t count, size_t offset = 0)
    {
        if (count) CUDA_CHECK(cudaMemcpy(ptr_ + offset, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* dst, size_t count, size_t offset = 0) const
    {
        if (count) CUDA_CHECK(cudaMemcpy(dst, ptr_ + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
};

} // namespace mpm
