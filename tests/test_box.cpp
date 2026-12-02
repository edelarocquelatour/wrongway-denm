// Unit tests for box geometry, IoU, the Mat inverse, and the box-state Kalman glue.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "bytetrack.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>

static bool close(double a, double b) {
    return std::fabs(a - b) < 1e-6;
}

int main() {
    // IoU
    assert(close(iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.0));
    assert(close(iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.0 / 150.0));  // overlap 50, union 150
    assert(close(iou({0, 0, 10, 10}, {100, 100, 10, 10}), 0.0));

    // xyah round-trip
    const Box  a{0, 0, 10, 20};
    const Xyah s = a.to_xyah();
    assert(close(s.cx, 5) && close(s.cy, 10) && close(s.a, 0.5) && close(s.h, 20));
    const Box e = Box::from_xyah(s);
    assert(close(e.x, 0) && close(e.y, 0) && close(e.w, 10) && close(e.h, 20));

    // Mat: inverse_of(M) * M == I on a non-trivial matrix (pivoting exercised)
    {
        Mat<3, 3> m;
        m(0, 0)           = 0;
        m(0, 1)           = 2;
        m(0, 2)           = 1;
        m(1, 0)           = 1;
        m(1, 1)           = 0;
        m(1, 2)           = 3;
        m(2, 0)           = 4;
        m(2, 1)           = 1;
        m(2, 2)           = 0;
        const Mat<3, 3> p = inverse_of(m) * m;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                assert(close(p(r, c), r == c ? 1.0 : 0.0));
    }

    // box-state KF: centre advances by its velocity under predict()
    Kalman<8, 4> kf = make_box_kf(1.0);
    set_state_box(kf, Box{0, 0, 20, 40});  // centre (10, 20)
    kf.x(4, 0) = 2.0;
    kf.x(5, 0) = -1.0;  // vcx = 2, vcy = -1
    kf.predict();
    const Box b = get_state_box(kf);
    assert(close(b.center().x, 12) && close(b.center().y, 19));

    std::puts("box + mat + kf: OK");
    return 0;
}
