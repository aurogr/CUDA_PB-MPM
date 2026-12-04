#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Positions with a scalar in w, and material indices, written by CUDA each frame.
layout(std430, set = 0, binding = 1) readonly buffer Positions { vec4 xyzs[]; };
layout(std430, set = 0, binding = 2) readonly buffer Materials { int material[]; };

layout(location = 0) out vec2 corner;
layout(location = 1) out vec3 color;

// Viridis, polynomial fit (sequential: low = dark violet, high = yellow).
vec3 viridis(float t)
{
    const vec3 c0 = vec3(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
    const vec3 c1 = vec3(0.1050930431085774, 1.404613529898575, 1.384590162594685);
    const vec3 c2 = vec3(-0.3308618287255563, 0.214847559468213, 0.09509516302823659);
    const vec3 c3 = vec3(-4.634230498983486, -5.799100973351585, -19.33244095627987);
    const vec3 c4 = vec3(6.228269936347081, 14.17993336680509, 56.69055260068105);
    const vec3 c5 = vec3(4.776384997670288, -13.74514537774601, -65.35303263337234);
    const vec3 c6 = vec3(-5.435455855934631, 4.645852612178535, 26.3124352495832);
    return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

// Blue - grey - red, grey at the centre (t = 0.5).
vec3 diverging(float t)
{
    const vec3 low = vec3(0.200, 0.549, 0.929);  // #338ced
    const vec3 mid = vec3(0.741, 0.741, 0.741);  // #bdbdbd
    const vec3 high = vec3(0.922, 0.384, 0.388); // #eb6263
    return t < 0.5 ? mix(low, mid, t * 2.0) : mix(mid, high, t * 2.0 - 1.0);
}

void main()
{
    const vec2 corners[4] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1));
    const vec4 p = xyzs[gl_InstanceIndex];
    corner = corners[gl_VertexIndex];
    const vec3 world = p.xyz + u.params.x * (corner.x * u.right.xyz + corner.y * u.up.xyz);
    gl_Position = u.viewProj * vec4(world, 1.0);

    const int mode = int(u.params.y);
    if (mode == kColorMaterial) {
        const uint m = uint(material[gl_InstanceIndex]) & 15u;
        color = unpackUnorm4x8(u.palette[m >> 2][m & 3u]).rgb;
    } else if (mode == kColorSequential) {
        color = viridis(clamp((p.w - u.range.x) / max(u.range.y - u.range.x, 1e-12), 0.0, 1.0));
    } else {
        color = diverging(clamp(0.5 + 0.5 * (p.w - u.range.x) / max(u.range.y, 1e-12), 0.0, 1.0));
    }
}
