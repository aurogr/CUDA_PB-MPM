#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace viewer {

// Writes tightly packed RGBA8 rows (top row first) as a PNG, creating parent directories.
void writePng(const std::filesystem::path& path, const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height);

} // namespace viewer
