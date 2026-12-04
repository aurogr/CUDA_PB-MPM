#include "io/ply.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace mpm::io {

void writePly(const std::string& path, const ParticleSnapshot& s, const std::vector<float>& volumeRatio)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    const size_t n = s.x.size();
    out << "ply\nformat binary_little_endian 1.0\n"
        << "comment written by xpb-mpm\n"
        << "element vertex " << n << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float vx\nproperty float vy\nproperty float vz\n"
        << "property float J\nproperty int material\n"
        << "end_header\n";

    // x86 and the GPUs we target are little-endian, so the in-memory layout is written as is.
    std::vector<char> record(8 * 4);
    for (size_t i = 0; i < n; ++i) {
        float f[7] = {s.x[i][0], s.x[i][1], s.x[i][2], s.v[i][0], s.v[i][1], s.v[i][2],
                      i < volumeRatio.size() ? volumeRatio[i] : 1.0f};
        std::memcpy(record.data(), f, sizeof(f));
        std::memcpy(record.data() + sizeof(f), &s.material[i], sizeof(int32_t));
        out.write(record.data(), record.size());
    }
    if (!out) throw std::runtime_error("failed writing " + path);
}

} // namespace mpm::io
