#pragma once
#include <array>
#include <cassert>
#include <stdexcept>
#include <cmath>
#include <utility>

// Fixed-size R x C matrix of doubles, row-major, zero-initialized.
template <int R, int C>
struct Mat {
    static_assert(R > 0 && C > 0, "Mat dimensions must be positive");
    std::array<double, R * C> a{};

    double& operator()(int row, int col) noexcept {
        assert(0 <= row && row < R && 0 <= col && col < C);
        return a[std::size_t(row * C + col)];
    }

    double operator()(int row, int col) const noexcept {
        assert(0 <= row && row < R && 0 <= col && col < C);
        return a[std::size_t(row * C + col)];
    }

    Mat operator+(const Mat& o) const noexcept {
        Mat out;
        for (std::size_t i = 0; i < a.size(); ++i)
            out.a[i] = a[i] + o.a[i];
        return out;
    }

    Mat operator-(const Mat& o) const noexcept {
        Mat out;
        for (std::size_t i = 0; i < a.size(); ++i)
            out.a[i] = a[i] - o.a[i];
        return out;
    }

    template <int C2>
    Mat<R, C2> operator*(const Mat<C, C2>& o) const noexcept {
        Mat<R, C2> m;
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < C; ++k) {
                const double lhs = (*this)(r, k);
                for (int c = 0; c < C2; ++c)
                    m(r, c) += lhs * o(k, c);
            }
        return m;
    }

    Mat<C, R> transpose() const noexcept {
        Mat<C, R> t;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
                t(c, r) = (*this)(r, c);
        return t;
    }

    static Mat identity() noexcept {
        static_assert(R == C, "identity() requires a square matrix");
        Mat m;
        for (int i = 0; i < R; ++i)
            m(i, i) = 1.0;
        return m;
    }
};

// Inverse by Gauss-Jordan elimination with partial pivoting. Asserts on a
// singular matrix: for the Kalman innovation covariance S = HPH' + R this
// cannot happen while R is positive definite.
template <int N>
Mat<N, N> inverse_of(const Mat<N, N>& in) {
    Mat<N, N> A = in;
    Mat<N, N> I = Mat<N, N>::identity();
    for (int col = 0; col < N; ++col) {
        int    piv  = col;
        double best = std::fabs(A(col, col));
        for (int r = col + 1; r < N; ++r) {
            const double v = std::fabs(A(r, col));
            if (v > best) {
                best = v;
                piv  = r;
            }
        }
        if (best <= 1e-12)
            throw std::runtime_error("inverse_of(): matrix is singular");
        if (piv != col) {
            for (int c = 0; c < N; ++c) {
                std::swap(A(col, c), A(piv, c));
                std::swap(I(col, c), I(piv, c));
            }
        }
        const double d = A(col, col);
        for (int c = 0; c < N; ++c) {
            A(col, c) /= d;
            I(col, c) /= d;
        }
        for (int r = 0; r < N; ++r) {
            if (r == col)
                continue;
            const double f = A(r, col);
            for (int c = 0; c < N; ++c) {
                A(r, c) -= f * A(col, c);
                I(r, c) -= f * I(col, c);
            }
        }
    }
    return I;
}
