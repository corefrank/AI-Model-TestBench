#include "worker.hpp"
#include <iostream>
using Pool = Workers<int, int>;
void require(bool b) {
  if (!b)
    throw std::runtime_error("test failed");
}
template <class F> void fails(F fn, std::string expected) {
  try {
    fn();
  } catch (const std::runtime_error &e) {
    require(e.what() == expected);
    return;
  }
  throw std::runtime_error("expected error");
}
int main() {
  for (int rep = 0; rep < 25; rep++) {
    std::promise<void> start, finish;
    auto release = finish.get_future();
    Pool pool(1, 1, [&](size_t, int n) {
      if (!n) {
        start.set_value();
        release.wait();
      }
      if (n == -1)
        throw std::runtime_error("worker failed");
      return n;
    });
    size_t d;
    auto running = pool.submit(0, d);
    start.get_future().get();
    auto waiting = pool.submit(1, d);
    require(d == 1);
    fails([&] { pool.submit(2, d, true); }, "queue full");
    fails([&] { pool.submit(3, d, false, std::chrono::milliseconds(1)); },
          "submit timeout");
    auto shutdown = std::async(std::launch::async, [&] { pool.close(true); });
    require(waiting.wait_for(std::chrono::seconds(2)) ==
            std::future_status::ready);
    fails([&] { waiting.get(); }, "cancelled");
    finish.set_value();
    shutdown.get();
    require(running.get() == 0);
    fails([&] { pool.submit(4, d); }, "closed pool");
    Pool second(2, 2, [](size_t, int n) {
      if (n < 0)
        throw std::runtime_error("worker failed");
      return n * n;
    });
    auto error = second.submit(-1, d);
    fails([&] { error.get(); }, "worker failed");
    std::vector<std::future<int>> answers;
    for (int i = 0; i < 100; i++)
      answers.push_back(second.submit(i, d));
    second.close();
    for (int i = 0; i < 100; i++)
      require(answers[i].get() == i * i);
  }
  std::cout << "25 cycles OK\n";
}
