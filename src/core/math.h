#pragma once

// Small fixed-size vector and matrix types, templated on the dimension D (2 or 3).
// Everything is __host__ __device__ so kernels and host code (and tests) share it.
// Conventions (docs/CONVENTIONS.md): row-major matrices, column vectors, and an SVD
// F = U * diag(sigma) * V^T where U and V are proper rotations and any reflection is
// carried by the sign of the smallest singular value.

#include <cuda_runtime.h>

#include <cmath>

#define MPM_HD __host__ __device__ inline

namespace mpm {

template <int D>
struct alignas(D == 2 ? 8 : 16) Vec {
    static_assert(D == 2 || D == 3, "only 2D and 3D are supported");
    float c[D];

    MPM_HD Vec() : c{} {}

    template <typename... A>
        requires(sizeof...(A) == D)
    MPM_HD Vec(A... a) : c{static_cast<float>(a)...}
    {
    }

    MPM_HD static Vec splat(float s)
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = s;
        return r;
    }

    MPM_HD static Vec fromArray(const float* p)
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = p[i];
        return r;
    }

    MPM_HD float& operator[](int i) { return c[i]; }
    MPM_HD float operator[](int i) const { return c[i]; }

    MPM_HD Vec operator-() const
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = -c[i];
        return r;
    }
    MPM_HD Vec operator+(const Vec& v) const
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = c[i] + v.c[i];
        return r;
    }
    MPM_HD Vec operator-(const Vec& v) const
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = c[i] - v.c[i];
        return r;
    }
    MPM_HD Vec operator*(float s) const
    {
        Vec r;
        for (int i = 0; i < D; ++i) r.c[i] = c[i] * s;
        return r;
    }
    MPM_HD Vec operator/(float s) const { return *this * (1.0f / s); }
    MPM_HD Vec& operator+=(const Vec& v) { return *this = *this + v; }
    MPM_HD Vec& operator-=(const Vec& v) { return *this = *this - v; }
    MPM_HD Vec& operator*=(float s) { return *this = *this * s; }
    MPM_HD Vec& operator/=(float s) { return *this = *this / s; }

    MPM_HD float dot(const Vec& v) const
    {
        float s = 0.0f;
        for (int i = 0; i < D; ++i) s += c[i] * v.c[i];
        return s;
    }
    MPM_HD float lengthSq() const { return dot(*this); }
    MPM_HD float length() const { return sqrtf(lengthSq()); }
    MPM_HD Vec normalized() const
    {
        float len = length();
        return len > 1e-8f ? *this / len : Vec();
    }
};

template <int D>
MPM_HD Vec<D> operator*(float s, const Vec<D>& v)
{
    return v * s;
}

MPM_HD Vec<3> cross(const Vec<3>& a, const Vec<3>& b)
{
    return Vec<3>(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}

template <int D>
struct alignas(16) Mat {
    static_assert(D == 2 || D == 3, "only 2D and 3D are supported");
    float m[D][D];

    MPM_HD Mat() : m{} {}

    MPM_HD static Mat identity()
    {
        Mat r;
        for (int i = 0; i < D; ++i) r.m[i][i] = 1.0f;
        return r;
    }
    MPM_HD static Mat diag(const Vec<D>& d)
    {
        Mat r;
        for (int i = 0; i < D; ++i) r.m[i][i] = d[i];
        return r;
    }
    // a * b^T
    MPM_HD static Mat outer(const Vec<D>& a, const Vec<D>& b)
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = a[i] * b[j];
        return r;
    }
    MPM_HD static Mat fromColumns(const Vec<D>* cols)
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = cols[j][i];
        return r;
    }

    MPM_HD float& operator()(int i, int j) { return m[i][j]; }
    MPM_HD float operator()(int i, int j) const { return m[i][j]; }

    MPM_HD Vec<D> column(int j) const
    {
        Vec<D> r;
        for (int i = 0; i < D; ++i) r[i] = m[i][j];
        return r;
    }

    MPM_HD Mat operator-() const { return *this * -1.0f; }
    MPM_HD Mat operator+(const Mat& o) const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }
    MPM_HD Mat operator-(const Mat& o) const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }
    MPM_HD Mat operator*(float s) const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = m[i][j] * s;
        return r;
    }
    MPM_HD Mat operator/(float s) const { return *this * (1.0f / s); }
    MPM_HD Mat operator*(const Mat& o) const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                float s = 0.0f;
                for (int k = 0; k < D; ++k) s += m[i][k] * o.m[k][j];
                r.m[i][j] = s;
            }
        return r;
    }
    MPM_HD Vec<D> operator*(const Vec<D>& v) const
    {
        Vec<D> r;
        for (int i = 0; i < D; ++i) {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += m[i][k] * v[k];
            r[i] = s;
        }
        return r;
    }
    MPM_HD Mat& operator+=(const Mat& o) { return *this = *this + o; }
    MPM_HD Mat& operator-=(const Mat& o) { return *this = *this - o; }
    MPM_HD Mat& operator*=(float s) { return *this = *this * s; }

    MPM_HD Mat transpose() const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = m[j][i];
        return r;
    }
    MPM_HD float trace() const
    {
        float s = 0.0f;
        for (int i = 0; i < D; ++i) s += m[i][i];
        return s;
    }
    // this * diag(d): scales column j by d[j].
    MPM_HD Mat mulDiag(const Vec<D>& d) const
    {
        Mat r;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) r.m[i][j] = m[i][j] * d[j];
        return r;
    }
    MPM_HD float det() const
    {
        if constexpr (D == 2) {
            return m[0][0] * m[1][1] - m[0][1] * m[1][0];
        } else {
            return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                   m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        }
    }
    // Returns the zero matrix when the matrix is (numerically) singular.
    MPM_HD Mat inverse() const
    {
        float d = det();
        float inv = fabsf(d) > 1e-8f ? 1.0f / d : 0.0f;
        Mat r;
        if constexpr (D == 2) {
            r.m[0][0] = m[1][1] * inv;
            r.m[0][1] = -m[0][1] * inv;
            r.m[1][0] = -m[1][0] * inv;
            r.m[1][1] = m[0][0] * inv;
        } else {
            r.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv;
            r.m[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv;
            r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv;
            r.m[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv;
            r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv;
            r.m[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv;
            r.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv;
            r.m[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv;
            r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv;
        }
        return r;
    }
};

template <int D>
MPM_HD Mat<D> operator*(float s, const Mat<D>& a)
{
    return a * s;
}

namespace detail {

// Sorts singular values in descending order, keeping U and V proper rotations:
// swapping two columns of both U and V and negating one of them leaves U*S*V^T unchanged.
template <int D>
MPM_HD void sortSingularValues(Mat<D>& u, Vec<D>& s, Mat<D>& v)
{
    for (int pass = 0; pass < D - 1; ++pass)
        for (int i = 0; i + 1 < D - pass; ++i) {
            if (s[i] >= s[i + 1]) continue;
            float t = s[i];
            s[i] = s[i + 1];
            s[i + 1] = t;
            for (int r = 0; r < D; ++r) {
                float a = u.m[r][i];
                u.m[r][i] = u.m[r][i + 1];
                u.m[r][i + 1] = -a;
                float b = v.m[r][i];
                v.m[r][i] = v.m[r][i + 1];
                v.m[r][i + 1] = -b;
            }
        }
}

// Any unit vector orthogonal to a (a must be unit length).
MPM_HD Vec<3> anyOrthogonal(const Vec<3>& a)
{
    Vec<3> axis = fabsf(a[0]) < 0.57f ? Vec<3>(1, 0, 0) : (fabsf(a[1]) < 0.57f ? Vec<3>(0, 1, 0) : Vec<3>(0, 0, 1));
    return cross(a, axis).normalized();
}

} // namespace detail

// Singular value decomposition F = U * diag(sigma) * V^T.
// U, V are proper rotations; sigma is sorted descending and only the last entry can be
// negative (when det(F) < 0).
MPM_HD void svd(const Mat<2>& f, Mat<2>& u, Vec<2>& sigma, Mat<2>& v)
{
    // Rotation part of the polar decomposition: the rotation maximising trace(R^T F).
    float x = f.m[0][0] + f.m[1][1];
    float y = f.m[1][0] - f.m[0][1];
    float scale = sqrtf(x * x + y * y);
    float c = scale > 1e-12f ? x / scale : 1.0f;
    float s = scale > 1e-12f ? y / scale : 0.0f;
    Mat<2> r;
    r.m[0][0] = c;
    r.m[0][1] = -s;
    r.m[1][0] = s;
    r.m[1][1] = c;

    // Symmetric part S = R^T F, diagonalised by one Jacobi rotation.
    Mat<2> sym = r.transpose() * f;
    float a = sym.m[0][0];
    float b = 0.5f * (sym.m[0][1] + sym.m[1][0]);
    float d = sym.m[1][1];
    float theta = 0.5f * atan2f(2.0f * b, a - d);
    float cv = cosf(theta), sv = sinf(theta);
    v.m[0][0] = cv;
    v.m[0][1] = -sv;
    v.m[1][0] = sv;
    v.m[1][1] = cv;
    sigma[0] = a * cv * cv + 2.0f * b * cv * sv + d * sv * sv;
    sigma[1] = a * sv * sv - 2.0f * b * cv * sv + d * cv * cv;
    u = r * v;
    detail::sortSingularValues(u, sigma, v);
}

MPM_HD void svd(const Mat<3>& f, Mat<3>& u, Vec<3>& sigma, Mat<3>& v)
{
    // Eigen-decompose F^T F with cyclic Jacobi rotations: F^T F = V diag(lambda) V^T.
    Mat<3> a = f.transpose() * f;
    v = Mat<3>::identity();
    for (int sweep = 0; sweep < 6; ++sweep) {
        float off = a.m[0][1] * a.m[0][1] + a.m[0][2] * a.m[0][2] + a.m[1][2] * a.m[1][2];
        float diagSq = a.m[0][0] * a.m[0][0] + a.m[1][1] * a.m[1][1] + a.m[2][2] * a.m[2][2];
        if (off <= 1e-14f * diagSq) break;
        for (int pair = 0; pair < 3; ++pair) {
            int p = pair == 2 ? 1 : 0;
            int q = pair == 0 ? 1 : 2;
            float apq = a.m[p][q];
            if (fabsf(apq) < 1e-30f) continue;
            float tau = (a.m[q][q] - a.m[p][p]) / (2.0f * apq);
            float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
            float c = 1.0f / sqrtf(1.0f + t * t);
            float s = t * c;
            Mat<3> j = Mat<3>::identity();
            j.m[p][p] = c;
            j.m[q][q] = c;
            j.m[p][q] = s;
            j.m[q][p] = -s;
            a = j.transpose() * a * j;
            v = v * j;
        }
    }

    // Sort eigenvectors by decreasing eigenvalue and make V a proper rotation.
    Vec<3> lambda(a.m[0][0], a.m[1][1], a.m[2][2]);
    Mat<3> dummy = Mat<3>::identity();
    detail::sortSingularValues(dummy, lambda, v);
    if (v.det() < 0.0f)
        for (int r = 0; r < 3; ++r) v.m[r][2] = -v.m[r][2];

    // U from Gram-Schmidt on F v_i (= sigma_i u_i); u2 = u0 x u1 keeps U a proper rotation.
    Vec<3> fv0 = f * v.column(0);
    Vec<3> fv1 = f * v.column(1);
    Vec<3> fv2 = f * v.column(2);
    Vec<3> u0 = fv0.length() > 1e-12f ? fv0.normalized() : Vec<3>(1, 0, 0);
    Vec<3> w1 = fv1 - u0 * u0.dot(fv1);
    Vec<3> u1 = w1.length() > 1e-6f * (fv0.length() + 1e-12f) ? w1.normalized() : detail::anyOrthogonal(u0);
    Vec<3> u2 = cross(u0, u1);
    Vec<3> cols[3] = {u0, u1, u2};
    u = Mat<3>::fromColumns(cols);
    sigma = Vec<3>(u0.dot(fv0), u1.dot(fv1), u2.dot(fv2));
}

// Polar decomposition F = R * S with R a proper rotation and S symmetric.
template <int D>
MPM_HD void polar(const Mat<D>& f, Mat<D>& r, Mat<D>& s)
{
    Mat<D> u, v;
    Vec<D> sigma;
    svd(f, u, sigma, v);
    r = u * v.transpose();
    s = v.mulDiag(sigma) * v.transpose();
}

} // namespace mpm
