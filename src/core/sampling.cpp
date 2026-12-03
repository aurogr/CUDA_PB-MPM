#include "core/sampling.h"

#include <cmath>
#include <random>

namespace mpm {

std::vector<Float3> sampleBall(int dim, const Float3& center, float radius, float spacing, float jitterFraction,
                               uint32_t seed)
{
    std::vector<Float3> out;
    if (spacing <= 0.0f || radius <= 0.0f) return out;

    std::mt19937 gen(seed);
    const float amount = jitterFraction * spacing;
    std::uniform_real_distribution<float> jitter(-amount, amount);

    // Integer lattice indices, so the set of points does not depend on accumulated rounding.
    // Inside test in lattice units, with a small tolerance so points exactly on the
    // surface are kept regardless of how radius and spacing round.
    const double rs = double(radius) / double(spacing);
    const double rs2 = rs * rs * (1.0 + 1e-6);
    const int n = static_cast<int>(std::floor(std::sqrt(rs2)));
    const int nz = dim == 3 ? n : 0;
    for (int i = -n; i <= n; ++i)
        for (int j = -n; j <= n; ++j)
            for (int k = -nz; k <= nz; ++k) {
                if (double(i * i + j * j + k * k) > rs2) continue;
                Float3 p{};
                p[0] = center[0] + i * spacing + jitter(gen);
                p[1] = center[1] + j * spacing + jitter(gen);
                if (dim == 3) p[2] = center[2] + k * spacing + jitter(gen);
                out.push_back(p);
            }
    return out;
}

} // namespace mpm
