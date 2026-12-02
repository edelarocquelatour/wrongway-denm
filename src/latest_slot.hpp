#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

// Single-slot handoff between one producer and one consumer: the producer
// overwrites, the consumer takes the newest. Whatever the consumer did not
// get to in time is dropped and counted. This is what turns a buffered live
// stream into "show me the present".
template <class T>
class LatestSlot {
public:
    // Producer side. Returns true if it replaced an unconsumed item (a drop).
    bool push(T item) {
        bool dropped;
        {
            std::lock_guard lk(m_);
            dropped = slot_.has_value();
            dropped_ += dropped;
            slot_ = std::move(item);
        }
        cv_.notify_one();
        return dropped;
    }

    // Producer side: no more items will come. Wakes a waiting consumer.
    void close() {
        {
            std::lock_guard lk(m_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    // Consumer side: blocks for the next item. Empty once closed and drained.
    std::optional<T> pop() {
        std::unique_lock lk(m_);
        cv_.wait(lk, [&] { return slot_.has_value() || closed_; });
        std::optional<T> out = std::move(slot_);
        slot_.reset();
        return out;
    }

    std::uint64_t dropped() const {
        std::lock_guard lk(m_);
        return dropped_;
    }

private:
    mutable std::mutex      m_;
    std::condition_variable cv_;
    std::optional<T>        slot_;
    std::uint64_t           dropped_ = 0;
    bool                    closed_  = false;
};
