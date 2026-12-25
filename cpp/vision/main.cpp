#include "gpu.hpp"
#include "task.hpp"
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
  if (argc != 8)
    throw std::invalid_argument(
        "vision plan sha256 source out count warmup mode");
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
  Slot slot(model, mode);
  auto loaded = Clock::now();
  // Warm with the first frame, then include that same frame in the measured
  // population.
  cv::Mat first = source.get(0);
  Frame sample(0);
  sample.prepare(first);
  for (int i = 0; i < warm; ++i)
    slot.run(sample.x, [&](const float *y) { decode(y, sample.ratio); });
  Writer writer(out);
  auto begin = Clock::now();
  for (int i = 0; i < count; ++i) {
    Job job(i);
    job.start = Clock::now();
    auto image = (i == 0 && source.cap.isOpened()) ? first : source.get(i);
    auto a = Clock::now();
    job.frame.prepare(image);
    job.queued = Clock::now();
    job.read = ms(job.start, a);
    job.pre = ms(a, job.queued);
    writer.write(process(slot, job, out, mode == "raw", 0));
  }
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
