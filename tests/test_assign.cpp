// Unit tests for the gated Hungarian assignment.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "assignment.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

// Build a CostMatrix from a table literal.
static CostMatrix table(std::vector<std::vector<double>> t) {
    CostMatrix m(int(t.size()), t.empty() ? 0 : int(t[0].size()));
    for (int i = 0; i < m.rows; ++i)
        for (int j = 0; j < m.cols; ++j)
            m(i, j) = t[i][j];
    return m;
}

int main() {
    // square: the diagonal is optimal
    {
        const Assignment a = linear_assignment(table({{1, 2}, {2, 1}}), 1e9);
        assert(a.matches.size() == 2);
        int c0 = -1, c1 = -1;
        for (auto& m : a.matches) {
            if (m.first == 0)
                c0 = m.second;
            if (m.first == 1)
                c1 = m.second;
        }
        assert(c0 == 0 && c1 == 1);
    }
    // rectangular (2 rows, 3 cols): the spare column is unmatched
    {
        Assignment a = linear_assignment(table({{0.1, 0.9, 0.9}, {0.9, 0.9, 0.1}}), 0.5);
        assert(a.matches.size() == 2 && a.unmatched_cols.size() == 1 && a.unmatched_cols[0] == 1);
    }
    // gating: a forced-but-poor pair is rejected, not matched
    {
        Assignment a = linear_assignment(table({{0.1, 0.9}, {0.9, 0.95}}), 0.5);
        assert(a.matches.size() == 1 && a.matches[0].first == 0 && a.matches[0].second == 0);
        assert(a.unmatched_rows.size() == 1 && a.unmatched_rows[0] == 1);
    }
    // gating happens inside the solve: an inadmissible pair (1, 1) must not steer the
    // assignment. Gating only after an unclamped solve picks the anti-diagonal
    // (0.45 + 0.45 < 0 + 1.00) and swaps two identities; the gated optimum keeps the
    // perfect match (0, 0) and leaves row 1 and column 1 unmatched. (docs/TECHNICAL.md 6.3)
    {
        const Assignment a = linear_assignment(table({{0.0, 0.45}, {0.45, 1.0}}), 0.8);
        assert(a.matches.size() == 1 && a.matches[0].first == 0 && a.matches[0].second == 0);
        assert(a.unmatched_rows.size() == 1 && a.unmatched_rows[0] == 1);
        assert(a.unmatched_cols.size() == 1 && a.unmatched_cols[0] == 1);
    }
    // degenerate shapes: zero rows still reports every column unmatched (and vice versa)
    {
        const Assignment a = linear_assignment(CostMatrix(0, 3), 0.5);
        assert(a.matches.empty() && a.unmatched_rows.empty() && a.unmatched_cols.size() == 3);
        const Assignment b = linear_assignment(CostMatrix(2, 0), 0.5);
        assert(b.matches.empty() && b.unmatched_rows.size() == 2 && b.unmatched_cols.empty());
    }
    // cost_matrix: works on a vector and on a view over indices alike
    {
        std::vector<double> rows{1, 2}, cols{10, 20, 30};
        CostMatrix          m = cost_matrix(rows, cols, [](double r, double c) { return c - r; });
        assert(m.rows == 2 && m.cols == 3 && m(1, 2) == 28);
        std::vector<int> idx{1};
        auto             view = idx | std::views::transform([&](int i) -> double { return rows[i]; });
        CostMatrix       m2   = cost_matrix(view, cols, [](double r, double c) { return c - r; });
        assert(m2.rows == 1 && m2(0, 0) == 8);
        // empty rows keep the column count
        const CostMatrix m3 = cost_matrix(std::vector<double>{}, cols, [](double r, double c) { return c - r; });
        assert(m3.rows == 0 && m3.cols == 3);
    }
    std::puts("assignment: OK");
    return 0;
}
