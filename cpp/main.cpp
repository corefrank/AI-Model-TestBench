// CPU FP32, single EON input and output. No serialization of executable objects.
#include <onnxruntime_cxx_api.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("usage: eon_runner model.onnx input.f32 output.f32");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "eon");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    const auto model = std::filesystem::u8path(argv[1]);
    Ort::Session session(env, model.c_str(), options);
    if (session.GetInputCount()!=1 || session.GetOutputCount()!=1)
        throw std::invalid_argument("expected one input and one output");
    const auto in_type = session.GetInputTypeInfo(0);
    const auto info = in_type.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    if (info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size()!=3 ||
        shape[0]!=-1 || shape[1]!=1 || shape[2]<=0)
        throw std::invalid_argument("expected dynamic FP32 [B,1,W]");
    const auto bytes = std::filesystem::file_size(argv[2]);
    if (!bytes || bytes > 256ULL*1024*1024 || bytes % (sizeof(float)*shape[2]))
        throw std::invalid_argument("incomplete or excessive batch");
    std::vector<float> data(bytes/sizeof(float));
    shape[0] = static_cast<int64_t>(data.size()/shape[2]);
    std::ifstream file(argv[2], std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("input read failed");
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(), shape.data(), shape.size());
    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name = session.GetInputNameAllocated(0, allocator);
    auto out_name = session.GetOutputNameAllocated(0, allocator);
    const char* inputs[] = {in_name.get()};
    const char* outputs[] = {out_name.get()};
    auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
    const auto actual = result[0].GetTensorTypeAndShapeInfo();
    if (actual.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || actual.GetShape()!=shape)
        throw std::runtime_error("unexpected reconstruction contract");
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(result[0].GetTensorData<float>()), bytes);
    out.close();
    if (!out) throw std::runtime_error("output write failed");
    std::cout << Ort::GetVersionString() << " CPU " << inputs[0] << " -> " << outputs[0]
              << " windows=" << shape[0] << "\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
