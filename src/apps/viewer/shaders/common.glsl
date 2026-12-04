// Shared by the viewer's shaders. Must match struct Uniforms in sceneRenderer.h (std140).
layout(set = 0, binding = 0) uniform Uniforms {
    mat4 viewProj;
    vec4 right;      // camera axes in world space (billboards)
    vec4 up;
    vec4 params;     // x: particle radius (m), y: colour mode, z: shaded (3D), w: unused
    vec4 range;      // sequential: (lo, hi); diverging: (centre, half span)
    uvec4 palette[4]; // 16 packed RGBA8 material colours
} u;

const int kColorMaterial = 0;
const int kColorSequential = 1;
const int kColorDiverging = 2;
