#pragma once
#include <algorithm>
#include <cassert>
#include <concepts>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

// Dense rows x cols cost matrix, row-major. Carries its shape explicitly so a
// matrix with zero rows still knows how many columns went unmatched.
struct CostMatrix {
    int                 rows = 0, cols = 0;
    std::vector<double> data;

    CostMatrix() = default;
    CostMatrix(int r, int c) : rows(r), cols(c), data(std::size_t(r) * c) {}

    double& operator()(int r, int c) noexcept {
        assert(0 <= r && r < rows && 0 <= c && c < cols);
        return data[std::size_t(r) * cols + c];
    }
    double operator()(int r, int c) const noexcept {
        assert(0 <= r && r < rows && 0 <= c && c < cols);
        return data[std::size_t(r) * cols + c];
    }
};

// cost(i, j) = cost(rows[i], cols[j]). Constrained on ranges rather than
// vectors so the caller can pass a plain vector in one place and a
// views::transform (e.g. "tracks[i] for i in unmatched") in another without copying.
template <std::ranges::random_access_range Rows, std::ranges::random_access_range Cols,
          std::regular_invocable<std::ranges::range_reference_t<Rows>, std::ranges::range_reference_t<Cols>> F>
[[nodiscard]] CostMatrix cost_matrix(const Rows& rows, const Cols& cols, F cost) {
    CostMatrix m(int(std::ranges::size(rows)), int(std::ranges::size(cols)));
    for (int i = 0; i < m.rows; ++i)
        for (int j = 0; j < m.cols; ++j)
            m(i, j) = cost(rows[i], cols[j]);
    return m;
}

// Result of a gated optimal assignment.
struct Assignment {
    std::vector<std::pair<int, int>> matches;  // (row, col) pairs kept
    std::vector<int>                 unmatched_rows;
    std::vector<int>                 unmatched_cols;
};

// Hungarian / Kuhn-Munkres on a square n x n row-major matrix (the e-maxx
// potentials formulation, O(n^3), 1-based internally). Returns col_for_row:
// row i is assigned column col_for_row[i]; every row gets exactly one column.
inline std::vector<int> hungarian_square(const std::vector<double>& a, int n) {
    constexpr double INF  = std::numeric_limits<double>::max();
    const auto       cost = [&](int row, int col) { return a[std::size_t(row - 1) * n + (col - 1)]; };

    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);  // row / column potentials (dual variables)
    std::vector<int>    row_of_col(n + 1, 0);          // current matching; 0 = column still free
    std::vector<double> min_reduced(n + 1);            // per column: cheapest reduced cost seen this round
    std::vector<int>    prev_col(n + 1, 0);            // augmenting-path predecessor of each column
    std::vector<char>   visited(n + 1);

    for (int row = 1; row <= n; ++row) {
        // Grow an augmenting path from `row`, Dijkstra-style over columns, until
        // it reaches a free column. Column 0 is a virtual start holding `row`.
        row_of_col[0] = row;
        int col       = 0;
        std::fill(min_reduced.begin(), min_reduced.end(), INF);
        std::fill(visited.begin(), visited.end(), 0);
        do {
            visited[col]       = 1;
            const int cur_row  = row_of_col[col];
            double    delta    = INF;
            int       next_col = -1;
            for (int j = 1; j <= n; ++j) {
                if (visited[j])
                    continue;
                const double reduced = cost(cur_row, j) - u[cur_row] - v[j];
                if (reduced < min_reduced[j]) {
                    min_reduced[j] = reduced;
                    prev_col[j]    = col;
                }
                if (min_reduced[j] < delta) {
                    delta    = min_reduced[j];
                    next_col = j;
                }
            }
            // Shift potentials by delta so the cheapest edge becomes tight (reduced cost 0).
            for (int j = 0; j <= n; ++j) {
                if (visited[j]) {
                    u[row_of_col[j]] += delta;
                    v[j] -= delta;
                } else {
                    min_reduced[j] -= delta;
                }
            }
            col = next_col;
        } while (row_of_col[col] != 0);

        // Flip the path: walking back to the start, each column takes its predecessor's row.
        do {
            const int prev  = prev_col[col];
            row_of_col[col] = row_of_col[prev];
            col             = prev;
        } while (col != 0);
    }

    std::vector<int> col_for_row(n, -1);
    for (int j = 1; j <= n; ++j)
        if (row_of_col[j] != 0)
            col_for_row[row_of_col[j] - 1] = j - 1;
    return col_for_row;
}

// Minimum-cost assignment on a rectangular cost matrix, with a gate: a pair is
// matched only if its cost < max_cost, otherwise its row and column are left
// unmatched. For tracking, cost is typically 1 - IoU and max_cost gates the
// minimum overlap.
//
// The gate is applied inside the solve, by clamping every cost to max_cost, not
// after it. Leaving a pair unmatched then costs exactly max_cost, so the solver
// maximises sum(max_cost - c) over admissible pairs, the objective of
// lap.lapjv(cost_limit) in reference ByteTrack (proof: docs/TECHNICAL.md 6.3).
// Gating only afterwards lets an inadmissible pair steer the solve: with
// c = [[0, .45], [.45, 1]] and max_cost .8 it swaps two identities instead of
// keeping the perfect match (0, 0). tests/test_assign.cpp pins that case.
[[nodiscard]] inline Assignment linear_assignment(const CostMatrix& cost, double max_cost) {
    const int  R = cost.rows, C = cost.cols;
    Assignment out;
    if (R == 0 || C == 0) {
        for (int i = 0; i < R; ++i)
            out.unmatched_rows.push_back(i);
        for (int j = 0; j < C; ++j)
            out.unmatched_cols.push_back(j);
        return out;
    }

    // Pad to a square n x n matrix. Exactly |R - C| padded cells are used by any
    // matching, so their cost is a constant and does not change the optimum.
    const int           n   = std::max(R, C);
    constexpr double    BIG = 1e9;
    std::vector<double> padded(std::size_t(n) * n, BIG);
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j)
            padded[std::size_t(i) * n + j] = std::min(cost(i, j), max_cost);  // gate inside the solve

    const std::vector<int> col_for_row = hungarian_square(padded, n);

    // Keep real pairs under the gate; everything else is reported as unmatched.
    std::vector<char> row_matched(R, 0), col_matched(C, 0);
    for (int i = 0; i < R; ++i) {
        const int j = col_for_row[i];
        if (j >= 0 && j < C && cost(i, j) < max_cost) {
            out.matches.push_back({i, j});
            row_matched[i] = 1;
            col_matched[j] = 1;
        }
    }
    for (int i = 0; i < R; ++i)
        if (!row_matched[i])
            out.unmatched_rows.push_back(i);
    for (int j = 0; j < C; ++j)
        if (!col_matched[j])
            out.unmatched_cols.push_back(j);
    return out;
}
