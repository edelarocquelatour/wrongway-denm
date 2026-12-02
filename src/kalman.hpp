#pragma once
#include "mat.hpp"

// Linear Kalman filter with N state and M measurement dimensions.
// The caller fills F, H, Q, R, P and the initial x; see make_box_kf().
template <int N, int M>
struct Kalman {
    static_assert(N >= M && M > 0, "state dimension must be at least the measurement dimension");

    Mat<N, 1> x;  // state
    Mat<N, N> P;  // state covariance
    Mat<N, N> F;  // transition
    Mat<N, N> Q;  // process noise
    Mat<M, N> H;  // measurement model
    Mat<M, M> R;  // measurement noise

    void predict() noexcept {
        x = F * x;
        P = F * P * F.transpose() + Q;
    }
    void update(const Mat<M, 1>& z) {
        const Mat<M, 1> y = z - H * x;
        const Mat<M, M> S = H * P * H.transpose() + R;
        const Mat<N, M> K = P * H.transpose() * inverse_of(S);
        x                 = x + K * y;
        P                 = (Mat<N, N>::identity() - K * H) * P;
    }
};
