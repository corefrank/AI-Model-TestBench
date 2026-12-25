#include "gpu.hpp"
#include "task.hpp"
#include "worker.hpp"
#include <filesystem>
#include <iomanip>
#include <thread>
namespace fs = std::filesystem;
using namespace vision;
struct Job {
  Frame frame;
  Time start, queued;
  double read, pre;
  explicit Job(int id) : frame(id) {}
};
struct Result {
  int id;
  double read, pre, wait, post, total;
  Timing t;
  std::vector<Detection> boxes;
};

void raw_file(fs::path path, const float *ptr, size_t n) {
  std::ofstream f(path, std::ios::binary);
  if (!f.write(reinterpret_cast<const char *>(ptr), n * sizeof(float)))
    throw std::runtime_error("raw file write");
}
Result process(Slot &slot, Job &job, const fs::path &out, bool raw, int delay) {
  auto &frame = job.frame;
  Result r{frame.id, job.read, job.pre, ms(job.queued)};
  if (delay)
    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  r.t = slot.run(frame.x, [&](const float *y) {
    auto a = Clock::now();
    r.boxes = decode(y, frame.ratio);
    r.post = ms(a);
    if (raw) {
      raw_file(out / (std::to_string(frame.id) + ".in"), frame.x.data(),
               inputs);
      raw_file(out / (std::to_string(frame.id) + ".out"), y, outputs);
    }
  });
  r.total = ms(job.start);
  return r;
}

struct Source {
  std::vector<std::string> paths;
  cv::VideoCapture cap;
  cv::Mat fixed;
  explicit Source(const std::string &arg) {
    if (arg.rfind("video:", 0) == 0) {
      if (!cap.open(arg.substr(6)))
        throw std::runtime_error("video open failed");
    } else if (arg.rfind("image:", 0) == 0) {
      fixed = cv::imread(arg.substr(6));
      if (fixed.empty())
        throw std::runtime_error("bad image");
    } else {
      std::ifstream f(arg);
      std::string line;
      while (std::getline(f, line))
        if (!line.empty())
          paths.push_back(line);
      if (paths.empty())
        throw std::runtime_error("empty input list");
    }
  }
  cv::Mat get(int id) {
    if (!fixed.empty())
      return fixed;
    if (!paths.empty())
      return cv::imread(paths.at(id % paths.size()));
    cv::Mat image;
    if (!cap.read(image))
      throw std::runtime_error("video ended before requested frame count");
    return image;
  }
};
struct Writer {
  std::ofstream times, boxes;
  int completed = 0;
  Writer(const fs::path &out)
      : times(out / "frames.csv"), boxes(out / "boxes.csv") {
    times.exceptions(std::ios::failbit | std::ios::badbit);
    boxes.exceptions(std::ios::failbit | std::ios::badbit);
    times << "id,read,pre,wait,stage,h2d,enqueue,gpu,d2h,post,total,allocate,"
             "release,copy_in,copy_out\n"
          << std::setprecision(10);
    boxes << "id,label,score,x,y,w,h\n" << std::setprecision(10);
  }
  void write(const Result &r) {
    auto &t = r.t;
    times << r.id << ',' << r.read << ',' << r.pre << ',' << r.wait << ','
          << t.stage << ',' << t.h2d << ',' << t.enqueue << ',' << t.gpu << ','
          << t.d2h << ',' << r.post << ',' << r.total << ',' << t.allocate
          << ',' << t.release << ',' << t.copy_in << ',' << t.copy_out << '\n';
    for (auto &d : r.boxes)
      boxes << r.id << ',' << d.label << ',' << d.score << ',' << d.box.x << ','
            << d.box.y << ',' << d.box.width << ',' << d.box.height << '\n';
    if (++completed % 100 == 0) {
      times.flush();
      boxes.flush();
    }
  }
};

int main(int argc, char **argv) try {
  if (argc != 8 && argc != 13)
    throw std::invalid_argument(
        "vision plan sha256 source out count warmup mode [workers capacity "
        "block|reject fps delay_ms]");
  cv::setNumThreads(1);
  fs::path out(argv[4]);
  int count = std::stoi(argv[5]), warm = std::stoi(argv[6]);
  std::string mode(argv[7]);
  if (count <= 0 || warm < 0 ||
      (mode != "pinned" && mode != "allocate" && mode != "sync" &&
       mode != "raw" && mode != "pageable"))
    throw std::invalid_argument("invalid count/warmup/mode");
  if (!fs::create_directories(out))
    throw std::runtime_error("new output directory required");
  Source source(argv[3]);
  auto start = Clock::now();
  Model model(argv[1], argv[2]);
  int workers = argc == 13 ? std::stoi(argv[8]) : 0,
      cap = argc == 13 ? std::stoi(argv[9]) : 1;
  std::string policy = argc == 13 ? argv[10] : "block";
  double fps = argc == 13 ? std::stod(argv[11]) : 0;
  int delay = argc == 13 ? std::stoi(argv[12]) : 0;
  if (workers < 0 || workers > 2 || cap < 1 || cap > 64 ||
      (policy != "block" && policy != "reject") || fps < 0 ||
      !std::isfinite(fps) || delay < 0 || delay > 1000)
    throw std::invalid_argument("bad pipeline settings");
  std::vector<std::unique_ptr<Slot>> slots;
  for (int i = 0; i < std::max(1, workers); i++)
    slots.push_back(std::make_unique<Slot>(model, mode));
  auto loaded = Clock::now();
  // Warm with the first frame, then include that same frame in the measured
  // population.
  cv::Mat first = source.get(0);
  Frame sample(0);
  sample.prepare(first);
  for (auto &slot : slots)
    for (int i = 0; i < warm; ++i)
      slot->run(sample.x, [&](const float *y) { decode(y, sample.ratio); });
  Writer writer(out);
  using Pool = Workers<Job, Result>;
  auto work = [&](size_t k, Job &job) {
    return process(*slots[k], job, out, mode == "raw", delay);
  };
  std::unique_ptr<Pool> pool;
  if (workers)
    pool = std::make_unique<Pool>(workers, cap, work);
  std::deque<std::future<Result>> pending;
  std::ofstream queue(out / "queue.csv");
  queue.exceptions(std::ios::failbit | std::ios::badbit);
  queue << "id,depth,dropped,arrival_ms,lag_ms,submit_ms\n"
        << std::setprecision(10);
  auto consume = [&] {
    if (pending.front().wait_for(std::chrono::seconds(10)) !=
        std::future_status::ready)
      throw std::runtime_error("result timeout");
    writer.write(pending.front().get());
    pending.pop_front();
  };
  auto begin = Clock::now();
  for (int i = 0; i < count; ++i) {
    Job job(i);
    Time due = begin;
    if (fps > 0) {
      due += std::chrono::duration_cast<Clock::duration>(
          std::chrono::duration<double>(i / fps));
      std::this_thread::sleep_until(due);
    }
    job.start = Clock::now();
    double arrival = ms(begin, job.start),
           lag = fps > 0 ? ms(due, job.start) : 0;
    auto image = (i == 0 && source.cap.isOpened()) ? first : source.get(i);
    auto a = Clock::now();
    job.frame.prepare(image);
    job.queued = Clock::now();
    job.read = ms(job.start, a);
    job.pre = ms(a, job.queued);
    size_t depth = 0;
    bool drop = false;
    auto submit = Clock::now();
    if (pool) {
      try {
        pending.emplace_back(
            pool->submit(std::move(job), depth, policy == "reject"));
      } catch (const Pool::Full &) {
        drop = true;
      }
    } else
      writer.write(work(0, job));
    queue << i << ',' << depth << ',' << drop << ',' << arrival << ',' << lag
          << ',' << (workers ? ms(submit) : 0) << '\n';
    while (!pending.empty() && (pending.size() >= size_t(cap + workers + 1) ||
                                pending.front().wait_for(std::chrono::seconds(
                                    0)) == std::future_status::ready))
      consume();
  }
  while (!pending.empty())
    consume();
  if (pool)
    pool->close();
  queue.flush();
  writer.times.flush();
  writer.boxes.flush();
  double wall = ms(begin);
  std::cout << std::setprecision(12) << "{\"load_ms\":" << ms(start, loaded)
            << ",\"deserialize_ms\":" << model.deserialize
            << ",\"warm_ms\":" << ms(loaded, begin)
            << ",\"frames\":" << writer.completed << ",\"wall_ms\":" << wall
            << ",\"fps\":" << 1000 * writer.completed / wall << "}\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
