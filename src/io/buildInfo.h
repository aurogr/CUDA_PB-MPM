#pragma once

namespace mpm::io {

// `git describe --always --dirty` of the source tree at build time.
const char* gitRevision();

} // namespace mpm::io
