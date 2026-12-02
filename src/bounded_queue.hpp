#pragma once
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

// Single-producer / single-consumer jitter buffer with backpressure.
//
// The producer pushes at the network's rhythm (bursty for HLS: a whole segment
// decodes at once); the consumer pops at the source's frame rate. When full,
// push() blocks until the consumer makes room, so the surplus stays wherever the
// producer gets it from (for FFmpeg: compressed packets, cheap) instead of being
// decoded and thrown away. pop() hands nothing out until `prefill` items have
// accumulated once, so the consumer starts with a cushion.
template <class T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity, std::size_t prefill = 1)
        : capacity_(capacity), prefill_(prefill < capacity ? prefill : capacity) {}

    // Producer side: blocks while full. Returns false once close() was called.
    bool push(T item) {
        {
            std::unique_lock lk(m_);
            cv_.wait(lk, [&] { return q_.size() < capacity_ || closed_; });
            if (closed_)
                return false;
            q_.push_back(std::move(item));
            primed_ = primed_ || q_.size() >= prefill_;
        }
        cv_.notify_all();
        return true;
    }

    // Either side: no more items. Unblocks a waiting producer and consumer.
    void close() {
        {
            std::lock_guard lk(m_);
            closed_ = true;
            primed_ = true;  // let the consumer drain what is there
        }
        cv_.notify_all();
    }

    // Consumer side: blocks until primed and non-empty. Empty once closed and drained.
    std::optional<T> pop() {
        std::optional<T> out;
        {
            std::unique_lock lk(m_);
            cv_.wait(lk, [&] { return (primed_ && !q_.empty()) || closed_; });
            if (q_.empty())
                return std::nullopt;
            out = std::move(q_.front());
            q_.pop_front();
        }
        cv_.notify_all();
        return out;
    }

    [[nodiscard]] std::size_t size() const {
        std::lock_guard lk(m_);
        return q_.size();
    }
    [[nodiscard]] bool ready() const {
        std::lock_guard lk(m_);
        return primed_;
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t prefill() const noexcept { return prefill_; }

private:
    const std::size_t       capacity_;
    const std::size_t       prefill_;
    mutable std::mutex      m_;
    std::condition_variable cv_;
    std::deque<T>           q_;
    bool                    primed_ = false;
    bool                    closed_ = false;
};
