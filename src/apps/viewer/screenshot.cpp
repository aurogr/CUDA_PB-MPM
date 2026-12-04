#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "screenshot.h"

#include <stdexcept>

namespace viewer {

void writePng(const std::filesystem::path& path, const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height)
{
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    if (!stbi_write_png(path.string().c_str(), int(width), int(height), 4, rgba.data(), int(width * 4)))
        throw std::runtime_error("could not write " + path.string());
}

} // namespace viewer
