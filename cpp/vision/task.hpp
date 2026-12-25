#pragma once
#include <algorithm>
#include <cmath>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <vector>

namespace vision {
struct Frame {
  int id;
  double ratio = 0;
  std::vector<float> x;
  explicit Frame(int n) : id(n) {}
  void prepare(const cv::Mat &raw) {
    if (raw.empty() || raw.type() != CV_8UC3)
      throw std::invalid_argument("invalid BGR frame");
    ratio = 416.0 / std::max(raw.rows, raw.cols);
    cv::Mat small;
    cv::resize(raw, small, {int(raw.cols * ratio), int(raw.rows * ratio)}, 0, 0,
               cv::INTER_LINEAR);
    cv::Mat pad(416, 416, CV_8UC3, cv::Scalar::all(114));
    small.copyTo(pad(cv::Rect(0, 0, small.cols, small.rows)));
    x.resize(3 * 416 * 416);
    cv::Mat channels[3];
    for (int i = 0; i < 3; i++)
      channels[i] = cv::Mat(416, 416, CV_32F, x.data() + i * 416 * 416);
    cv::Mat fp;
    pad.convertTo(fp, CV_32F);
    cv::split(fp, channels);
  }
};
struct Detection {
  cv::Rect2d box;
  float score;
  int label;
};
inline std::vector<Detection> decode(const float *a, double ratio) {
  std::vector<cv::Rect2d> boxes;
  std::vector<float> scores;
  std::vector<int> labels, idx;
  for (int stride : {8, 16, 32}) {
    float scale = float(stride) / float(ratio);
    for (int i = 0; i < 416 / stride; i++)
      for (int j = 0; j < 416 / stride; j++, a += 85) {
        auto top = std::max_element(a + 5, a + 85);
        float score = a[4] * (*top);
        if (score <= 0.1f)
          continue;
        float w = std::exp(a[2]) * scale, h = std::exp(a[3]) * scale;
        boxes.emplace_back((a[0] + j) * scale - w * .5f,
                           (a[1] + i) * scale - h * .5f, w, h);
        scores.push_back(score);
        labels.push_back(int(top - a - 5));
      }
  }
  cv::dnn::NMSBoxes(boxes, scores, 0.1f, 0.45f, idx);
  std::vector<Detection> result;
  for (auto i : idx)
    result.push_back({boxes[i], scores[i], labels[i]});
  return result;
}
} // namespace vision
