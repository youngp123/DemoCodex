#pragma once
#include <string>

#include "hh/hh_alg_api.hpp"

// #include "algorithms/facereg/face_reg.h"

#include <cctype>

#include "algorithms/builtin_factory_registry.hpp"



#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <utility>

#include "common/common_image.hpp"
#include "core/inference_backend.hpp"
#include "hh/logger.hpp"

#include <opencv2/imgproc.hpp>
#include "common/common_inter_func.h"

#include <cmath>
#include <Eigen/Dense>
#include <iostream>


namespace hh {
namespace internal {

struct FaceRecognizeConfig {
  hh::Backend backend = hh::Backend::kOnnxRuntime;
  ModelMem model_mem;
  std::string model_path;
  hh::ModelOption model_option;
  int input_width = 128;
  int input_height = 128;
};


class FaceRecognizeIthm : public IAlgorithm
{
private:
  struct PreprocessResult
{
    hh::core::InputData input;
      // 内存释放函数
  std::function<void(hh::core::InputData)> release;
    std::vector<Landmark> landmark;
    int orig_w = 0;
    int orig_h = 0;
};
public:
    explicit FaceRecognizeIthm(FaceRecognizeConfig config) : config_(std::move(config))
    {
    }
    ErrorCode Initialize(const RuntimeConfig& runtime);
    ErrorCode Run(const DataPacket& input, DataPacket* output);

protected:
    ErrorCode InitializeBackend();
    ErrorCode RunBackend(const cv::Mat& image,
                         DataPacket* output);

    ErrorCode Preprocess(const cv::Mat& image,
                     int input_w,
                     int input_h,
                     PreprocessResult* result,bool NCHW=true);
    ErrorCode Postprocess(const float* x_data, std::vector<std::vector<float> >* features);

    FaceRecognizeConfig config_;
    std::string model_path_;
    bool initialized_ = false;

    std::unique_ptr<core::IInferenceBackend> backend_;
    std::vector<int64_t> input_shape_;
    std::string sDefaultModelName = "facereg.onnx";
    std::string sModuleName = "FaceRecognize";

};

// 内部调用函数
class FaceRecognize : public FaceRecognizeIthm
{
public:
  FaceRecognize(FaceRecognizeConfig config):FaceRecognizeIthm(config){}
public:
  int face_getfeature(const cv::Mat& image, hh::internal::FaceBoxInfo boxlandmarks, std::vector<float>& face_features);
  float post_face_compare_single(std::vector<float> face_base_features,std::vector<float> face_pred_features);

};


AlgorithmPtr CreateFaceRecognize(const FaceRecognizeConfig& config);



} // namespace internal
} // namespace hh

