#pragma once
#include <NvInfer.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
// bcrypt depends on the Windows types above.
#include <bcrypt.h>
#else
#include <openssl/sha.h>
#endif

namespace vision {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
inline double ms(Time a, Time b = Clock::now()) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
inline void check(cudaError_t s) {
  if (s != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(s));
}
constexpr size_t inputs = 3 * 416 * 416, outputs = 3549 * 85;

inline std::string sha256(const std::vector<char> &data) {
  unsigned char bytes[32];
#ifdef _WIN32
  if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, (PUCHAR)data.data(),
                 static_cast<ULONG>(data.size()), bytes, 32) != 0)
    throw std::runtime_error("BCryptHash");
#else
  SHA256(reinterpret_cast<const unsigned char *>(data.data()), data.size(),
         bytes);
#endif
  std::string out;
  for (auto b : bytes) {
    out += "0123456789abcdef"[b >> 4];
    out += "0123456789abcdef"[b & 15];
  }
  return out;
}
struct Logger : nvinfer1::ILogger {
  void log(Severity s, char const *msg) noexcept override {
    if (s <= Severity::kWARNING)
      std::cerr << msg << "\n";
  }
};
struct Model {
  Logger log;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  double deserialize = 0;
  Model(const std::string &path, const std::string &expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    auto size = f.tellg();
    if (!f || size <= 0 || size > 128 * 1024 * 1024)
      throw std::runtime_error("missing or invalid plan");
    std::vector<char> bytes(static_cast<size_t>(size));
    if (!f.seekg(0).read(bytes.data(), size) || sha256(bytes) != expected)
      throw std::runtime_error("plan SHA256");
    check(cudaSetDevice(0));
    runtime.reset(nvinfer1::createInferRuntime(log));
    if (!runtime)
      throw std::runtime_error("runtime");
    auto a = Clock::now();
    engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    deserialize = ms(a);
    if (!engine || engine->getNbIOTensors() != 2)
      throw std::runtime_error("invalid engine");
    validate("images", {1, 3, 416, 416}, nvinfer1::TensorIOMode::kINPUT);
    validate("predictions", {1, 3549, 85}, nvinfer1::TensorIOMode::kOUTPUT);
  }
  void validate(const char *name, std::vector<int> shape,
                nvinfer1::TensorIOMode mode) {
    auto d = engine->getTensorShape(name);
    if (d.nbDims != int(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), d.d) ||
        engine->getTensorIOMode(name) != mode ||
        engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
        engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
        engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE)
      throw std::runtime_error(std::string("invalid tensor ") + name);
  }
};

struct Stream {
  cudaStream_t s{};
  Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  Stream(const Stream &) = delete;
  ~Stream() { cudaStreamDestroy(s); }
};
struct Event {
  cudaEvent_t e{};
  Event() { check(cudaEventCreate(&e)); }
  Event(const Event &) = delete;
  ~Event() { cudaEventDestroy(e); }
};
struct Buffer {
  float *ptr = nullptr;
  enum Kind { Device, Pinned, Pageable } kind;
  Buffer(size_t n, Kind k) : kind(k) {
    if (k == Device)
      check(cudaMalloc((void **)&ptr, n * sizeof(float)));
    else if (k == Pinned)
      check(cudaMallocHost((void **)&ptr, n * sizeof(float)));
    else
      ptr = new float[n];
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (kind == Device)
      cudaFree(ptr);
    else if (kind == Pinned)
      cudaFreeHost(ptr);
    else
      delete[] ptr;
  }
};
struct IO {
  Buffer in, out, dx, dy;
  explicit IO(bool pin)
      : in(inputs, pin ? Buffer::Pinned : Buffer::Pageable),
        out(outputs, pin ? Buffer::Pinned : Buffer::Pageable),
        dx(inputs, Buffer::Device), dy(outputs, Buffer::Device) {}
};
struct Timing {
  double allocate = 0, release = 0, stage = 0, enqueue = 0, h2d = 0, gpu = 0,
         d2h = 0, copy_in = 0, copy_out = 0;
};

// One owner per inference worker. Synchronize before recycling or releasing
// storage.
class Slot {
  Stream stream;
  std::array<Event, 4> events;
  std::unique_ptr<IO> io;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  bool pin, temporary, sync;
  double elapsed(int i) {
    float dt;
    check(cudaEventElapsedTime(&dt, events[i].e, events[i + 1].e));
    return dt;
  }

public:
  Slot(Model &m, const std::string &mode)
      : context(m.engine->createExecutionContext()), pin(mode != "pageable"),
        temporary(mode == "allocate"), sync(mode == "sync") {
    if (!context)
      throw std::runtime_error("context");
    if (!temporary)
      io = std::make_unique<IO>(pin);
  }
  ~Slot() { cudaStreamSynchronize(stream.s); }
  template <class Consume>
  Timing run(const std::vector<float> &x, Consume consume) {
    if (x.size() != inputs)
      throw std::invalid_argument("wrong input size");
    Timing t;
    if (temporary) {
      auto a = Clock::now();
      io = std::make_unique<IO>(pin);
      t.allocate = ms(a);
    }
    auto a = Clock::now();
    std::memcpy(io->in.ptr, x.data(), inputs * sizeof(float));
    t.stage = ms(a);
    if (!context->setTensorAddress("images", io->dx.ptr) ||
        !context->setTensorAddress("predictions", io->dy.ptr))
      throw std::runtime_error("setTensorAddress");
    auto mark = [&](int i) { check(cudaEventRecord(events[i].e, stream.s)); };
    mark(0);
    a = Clock::now();
    if (sync)
      check(cudaMemcpy(io->dx.ptr, io->in.ptr, inputs * sizeof(float),
                       cudaMemcpyHostToDevice));
    else
      check(cudaMemcpyAsync(io->dx.ptr, io->in.ptr, inputs * sizeof(float),
                            cudaMemcpyHostToDevice, stream.s));
    t.copy_in = ms(a);
    mark(1);
    a = Clock::now();
    if (!context->enqueueV3(stream.s))
      throw std::runtime_error("enqueueV3");
    t.enqueue = ms(a);
    mark(2);
    if (sync)
      check(cudaStreamSynchronize(stream.s));
    a = Clock::now();
    if (sync)
      check(cudaMemcpy(io->out.ptr, io->dy.ptr, outputs * sizeof(float),
                       cudaMemcpyDeviceToHost));
    else
      check(cudaMemcpyAsync(io->out.ptr, io->dy.ptr, outputs * sizeof(float),
                            cudaMemcpyDeviceToHost, stream.s));
    t.copy_out = ms(a);
    mark(3);
    check(cudaEventSynchronize(events[3].e));
    t.h2d = elapsed(0);
    t.gpu = elapsed(1);
    t.d2h = elapsed(2);
    consume(io->out.ptr);
    if (temporary) {
      a = Clock::now();
      io.reset();
      t.release = ms(a);
    }
    return t;
  }
};
} // namespace vision
