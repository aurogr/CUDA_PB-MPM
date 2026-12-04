#pragma once

// Orbit camera for 3D scenes and pan/zoom camera for 2D scenes, producing Vulkan clip-space
// matrices (y down, depth in [0, 1]). Matrices are column-major float[16], as GLSL expects.

#include <algorithm>
#include <array>
#include <cmath>

namespace viewer {

using Vec3 = std::array<float, 3>;
using Mat4 = std::array<float, 16>;

inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline float dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 normalize(const Vec3& a)
{
    const float l = std::sqrt(dot(a, a));
    return {a[0] / l, a[1] / l, a[2] / l};
}

inline Mat4 multiply(const Mat4& a, const Mat4& b)
{
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k) r[c * 4 + row] += a[k * 4 + row] * b[c * 4 + k];
    return r;
}

struct CameraMatrices {
    Mat4 viewProj{};
    Vec3 right{1, 0, 0}; // world-space camera axes, for billboards
    Vec3 up{0, 1, 0};
};

class Camera {
public:
    // Frames the box [lo, hi] (z ignored in 2D) for a viewport of the given aspect ratio.
    void frame(int dim, const Vec3& lo, const Vec3& hi, float aspect)
    {
        dim_ = dim;
        lo_ = lo;
        hi_ = hi;
        target_ = {0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2])};
        const float size = std::max({hi[0] - lo[0], hi[1] - lo[1], dim == 3 ? hi[2] - lo[2] : 0.0f});
        extent_ = size;
        yaw_ = 0.6f;
        pitch_ = 0.45f;
        distance_ = 1.7f * size;
        halfHeight_ = 0.55f * std::max(hi[1] - lo[1], (hi[0] - lo[0]) / std::max(aspect, 0.1f));
    }

    // Mouse drag in pixels.
    void orbit(float dxPixels, float dyPixels)
    {
        if (dim_ != 3) return;
        yaw_ -= 0.008f * dxPixels;
        pitch_ = std::clamp(pitch_ + 0.008f * dyPixels, -1.55f, 1.55f);
    }

    void pan(float dxPixels, float dyPixels, float viewportHeight)
    {
        const CameraMatrices m = matrices(1.0f);
        // World units per pixel at the target.
        const float scale = dim_ == 3 ? 2.0f * distance_ * std::tan(0.5f * kFovY) / viewportHeight
                                      : 2.0f * halfHeight_ / viewportHeight;
        for (int a = 0; a < 3; ++a) target_[a] += scale * (-dxPixels * m.right[a] + dyPixels * m.up[a]);
    }

    // Positive steps zoom in.
    void zoom(float steps)
    {
        const float factor = std::pow(0.88f, steps);
        if (dim_ == 3)
            distance_ = std::clamp(distance_ * factor, 0.02f * extent_, 20.0f * extent_);
        else
            halfHeight_ = std::clamp(halfHeight_ * factor, 0.005f * extent_, 5.0f * extent_);
    }

    void reset(float aspect) { frame(dim_, lo_, hi_, aspect); }

    CameraMatrices matrices(float aspect) const
    {
        CameraMatrices out;
        if (dim_ == 2) {
            const float h = halfHeight_, w = h * aspect;
            const float l = target_[0] - w, r = target_[0] + w, b = target_[1] - h, t = target_[1] + h;
            Mat4 m{};
            m[0] = 2.0f / (r - l);
            m[5] = -2.0f / (t - b); // Vulkan clip space has y down
            m[10] = 0.0f;
            m[12] = -(r + l) / (r - l);
            m[13] = (t + b) / (t - b);
            m[14] = 0.5f;
            m[15] = 1.0f;
            out.viewProj = m;
            return out;
        }

        const Vec3 eye = {target_[0] + distance_ * std::cos(pitch_) * std::sin(yaw_),
                          target_[1] + distance_ * std::sin(pitch_),
                          target_[2] + distance_ * std::cos(pitch_) * std::cos(yaw_)};
        const Vec3 f = normalize(sub(target_, eye));
        const Vec3 s = normalize(cross(f, {0.0f, 1.0f, 0.0f}));
        const Vec3 u = cross(s, f);
        Mat4 view{};
        view[0] = s[0];
        view[4] = s[1];
        view[8] = s[2];
        view[1] = u[0];
        view[5] = u[1];
        view[9] = u[2];
        view[2] = -f[0];
        view[6] = -f[1];
        view[10] = -f[2];
        view[12] = -dot(s, eye);
        view[13] = -dot(u, eye);
        view[14] = dot(f, eye);
        view[15] = 1.0f;

        const float zNear = 0.01f * distance_, zFar = distance_ + 4.0f * extent_;
        const float g = 1.0f / std::tan(0.5f * kFovY);
        Mat4 proj{};
        proj[0] = g / aspect;
        proj[5] = -g;
        proj[10] = zFar / (zNear - zFar);
        proj[11] = -1.0f;
        proj[14] = zNear * zFar / (zNear - zFar);

        out.viewProj = multiply(proj, view);
        out.right = s;
        out.up = u;
        return out;
    }

private:
    static constexpr float kFovY = 0.785398f; // 45 degrees

    int dim_ = 3;
    Vec3 lo_{}, hi_{1, 1, 1};
    Vec3 target_{};
    float extent_ = 1.0f;
    float yaw_ = 0.0f, pitch_ = 0.0f, distance_ = 1.0f; // 3D
    float halfHeight_ = 1.0f;                            // 2D
};

} // namespace viewer
