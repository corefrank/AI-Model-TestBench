#pragma once
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

// Each worker owns one slot. The caller owns this pool and calls close or
// cancel from the control thread. No lock held during work or join.
template <class Input, class Output> class Workers {
  using Work = std::function<Output(size_t, Input &)>;
  struct Task {
    Input input;
    std::promise<Output> promise;
  };
  std::deque<Task> jobs;
  std::mutex mu;
  std::condition_variable ready, space;
  size_t capacity;
  bool closed = false;
  Work work;
  std::vector<std::thread> threads;
  void loop(size_t id) {
    while (true) {
      std::unique_lock<std::mutex> lock(mu);
      ready.wait(lock, [&] { return closed || !jobs.empty(); });
      if (jobs.empty())
        return;
      auto task = std::move(jobs.front());
      jobs.pop_front();
      lock.unlock();
      space.notify_one();
      try {
        task.promise.set_value(work(id, task.input));
      } catch (...) {
        task.promise.set_exception(std::current_exception());
      }
    }
  }

public:
  class Full : public std::runtime_error {
  public:
    Full() : runtime_error("queue full") {}
  };
  Workers(size_t n, size_t limit, Work fn)
      : capacity(limit), work(std::move(fn)) {
    if (!n || !limit)
      throw std::invalid_argument("empty pool");
    try {
      for (size_t i = 0; i < n; i++)
        threads.emplace_back([this, i] { loop(i); });
    } catch (...) {
      close();
      throw;
    }
  }
  ~Workers() { close(); }
  std::future<Output>
  submit(Input input, size_t &depth, bool reject = false,
         std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    Task task{std::move(input), {}};
    auto future = task.promise.get_future();
    std::unique_lock<std::mutex> lock(mu);
    if (!closed && jobs.size() == capacity) {
      depth = jobs.size();
      if (reject)
        throw Full();
      if (!space.wait_for(lock, timeout,
                          [&] { return closed || jobs.size() < capacity; }))
        throw std::runtime_error("submit timeout");
    }
    if (closed)
      throw std::runtime_error("closed pool");
    jobs.push_back(std::move(task));
    depth = jobs.size();
    lock.unlock();
    ready.notify_one();
    return future;
  }
  void close(bool cancel = false) {
    {
      std::lock_guard<std::mutex> lock(mu);
      closed = true;
      if (cancel)
        while (!jobs.empty()) {
          jobs.front().promise.set_exception(
              std::make_exception_ptr(std::runtime_error("cancelled")));
          jobs.pop_front();
        }
    }
    ready.notify_all();
    space.notify_all();
    for (auto &t : threads)
      if (t.joinable())
        t.join();
  }
};
