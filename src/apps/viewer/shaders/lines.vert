#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec4 inColor; // RGBA8 UNORM
layout(location = 0) out vec4 color;

void main()
{
    gl_Position = u.viewProj * vec4(position, 1.0);
    color = inColor;
}
