#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 corner;
layout(location = 1) in vec3 color;
layout(location = 0) out vec4 outColor;

void main()
{
    const float r2 = dot(corner, corner);
    if (r2 > 1.0) discard;
    if (u.params.z > 0.5) {
        // Shade the disc as a sphere, lit from the upper left in view space.
        const vec3 n = vec3(corner.x, corner.y, sqrt(1.0 - r2));
        const float diffuse = max(dot(n, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
        outColor = vec4(color * (0.35 + 0.65 * diffuse), 1.0);
    } else {
        outColor = vec4(color, 1.0);
    }
}
