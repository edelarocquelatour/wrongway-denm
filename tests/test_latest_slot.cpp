// LatestSlot: a fast producer and a slow consumer. The consumer must see items in
// order, always the newest available, and popped + dropped must equal produced.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "latest_slot.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    constexpr int    N = 500;
    LatestSlot<int>  slot;
    std::vector<int> got;

    std::thread producer([&] {
        for (int i = 0; i < N; ++i)
            slot.push(i);
        slot.close();
    });
    while (auto v = slot.pop()) {
        got.push_back(*v);
        std::this_thread::sleep_for(std::chrono::microseconds(200));  // slower than the producer
    }
    producer.join();

    assert(!got.empty() && got.back() == N - 1);  // the last item is never dropped
    for (std::size_t i = 1; i < got.size(); ++i)
        assert(got[i] > got[i - 1]);           // in order, no repeats
    assert(got.size() + slot.dropped() == N);  // every item was either seen or counted as dropped
    assert(slot.dropped() > 0);                // and the slow consumer really did drop some

    // Closed + drained: pop() returns empty immediately, no hang.
    assert(!slot.pop().has_value());

    // Unconsumed item survives close(): consumer still gets the last frame.
    LatestSlot<int> tail;
    tail.push(7);
    tail.close();
    assert(tail.pop() == 7 && !tail.pop());

    std::printf("latest_slot: OK (%zu seen, %llu dropped of %d)\n", got.size(), (unsigned long long)slot.dropped(), N);
    return 0;
}
