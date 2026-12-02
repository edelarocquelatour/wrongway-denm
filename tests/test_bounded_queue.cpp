// BoundedQueue: backpressure (push blocks when full), prefill gating, close/drain,
// and fast-producer/slow-consumer: nothing lost, everything in order.
#undef NDEBUG  // asserts are the test; keep them in Release builds too
#include "bounded_queue.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    // Prefill: not ready until `prefill` items are banked, then stays ready.
    {
        BoundedQueue<int> q(10, 3);
        q.push(1);
        q.push(2);
        assert(!q.ready());
        q.push(3);
        assert(q.ready());
        assert(q.pop() == 1 && q.pop() == 2 && q.pop() == 3);
        assert(q.ready() && q.size() == 0);  // once primed, a drained queue just waits for the next item
    }
    // Backpressure: a push into a full queue blocks until a pop makes room.
    {
        BoundedQueue<int> q(2);
        q.push(1);
        q.push(2);
        std::atomic<bool> pushed{false};
        std::thread       producer([&] {
            q.push(3);  // must block here
            pushed = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        assert(!pushed && q.size() == 2);
        assert(q.pop() == 1);
        producer.join();
        assert(pushed && q.size() == 2);
        q.close();
        assert(q.pop() == 2 && q.pop() == 3 && !q.pop());
    }
    // close() releases a blocked producer with false, and the consumer still drains.
    {
        BoundedQueue<int> q(1);
        q.push(1);
        std::thread producer([&] { assert(!q.push(2)); });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        q.close();
        producer.join();
        assert(q.pop() == 1 && !q.pop());
    }
    // Fast producer, slow consumer: every item arrives, in order, none duplicated.
    {
        constexpr int     N = 300;
        BoundedQueue<int> q(8, 4);
        std::vector<int>  got;
        std::thread       producer([&] {
            for (int i = 0; i < N; ++i)
                q.push(i);
            q.close();
        });
        while (auto v = q.pop()) {
            got.push_back(*v);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        producer.join();
        assert(int(got.size()) == N);
        for (int i = 0; i < N; ++i)
            assert(got[i] == i);
        assert(!q.pop().has_value());  // closed + drained: returns immediately
    }
    std::puts("bounded_queue: OK");
    return 0;
}
