#pragma once

// Launch configuration shared by the solver kernels.

namespace mpm {

inline constexpr int kBlock = 256;

inline int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

} // namespace mpm
