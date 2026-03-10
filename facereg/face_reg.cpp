#include "algorithms/facereg/face_reg.h"

#ifndef HH_FACE_RECOGNIZE

namespace hh {
namespace internal {

cv::Mat similarTransform(std::vector<cv::Point2f>& src, std::vector<cv::Point2f>& dst)
{
    if (src.size() != dst.size() || src.empty())
    {
        return cv::Mat();
    }

    int num_points = static_cast<int>(src.size());

    // 计算均值
    cv::Point2f src_mean(0.0f, 0.0f);
    cv::Point2f dst_mean(0.0f, 0.0f);

    for (int i = 0; i < num_points; ++i)
    {
        src_mean += src[i];
        dst_mean += dst[i];
    }
    src_mean /= static_cast<float>(num_points);
    dst_mean /= static_cast<float>(num_points);

    // 中心化
    std::vector<cv::Point2f> src_centered(num_points);
    std::vector<cv::Point2f> dst_centered(num_points);

    for (int i = 0; i < num_points; ++i)
    {
        src_centered[i] = src[i] - src_mean;
        dst_centered[i] = dst[i] - dst_mean;
    }

    // 计算缩放
    float src_var = 0.0f;
    float scale_numerator = 0.0f;

    for (int i = 0; i < num_points; ++i)
    {
        src_var += src_centered[i].dot(src_centered[i]);
        scale_numerator += dst_centered[i].dot(src_centered[i]);
    }

    float scale = scale_numerator / (src_var + 1e-8f);

    // 计算H矩阵
    Eigen::Matrix2f H = Eigen::Matrix2f::Zero();
    for (int i = 0; i < num_points; ++i)
    {
        H(0, 0) += src_centered[i].x * dst_centered[i].x;
        H(0, 1) += src_centered[i].x * dst_centered[i].y;
        H(1, 0) += src_centered[i].y * dst_centered[i].x;
        H(1, 1) += src_centered[i].y * dst_centered[i].y;
    }

    // 使用Eigen进行SVD分解
    Eigen::JacobiSVD<Eigen::Matrix2f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix2f U = svd.matrixU();
    Eigen::Matrix2f V = svd.matrixV();

    // 计算旋转矩阵 R = V * U^T
    Eigen::Matrix2f R = V * U.transpose();

    // 防止镜像翻转
    if (R.determinant() < 0)
    {
        V.col(1) *= -1;
        R = V * U.transpose();
    }

    // 计算平移
    Eigen::Vector2f src_mean_eigen(src_mean.x, src_mean.y);
    Eigen::Vector2f dst_mean_eigen(dst_mean.x, dst_mean.y);
    Eigen::Vector2f t = dst_mean_eigen - scale * (R * src_mean_eigen);

    // 构造变换矩阵
    cv::Mat trans_mat = cv::Mat::zeros(2, 3, CV_32F);
    trans_mat.at<float>(0, 0) = scale * R(0, 0);
    trans_mat.at<float>(0, 1) = scale * R(0, 1);
    trans_mat.at<float>(1, 0) = scale * R(1, 0);
    trans_mat.at<float>(1, 1) = scale * R(1, 1);
    trans_mat.at<float>(0, 2) = t(0);
    trans_mat.at<float>(1, 2) = t(1);

    return trans_mat;
}

cv::Mat alignment_1(const cv::Mat& face_crop_img, std::vector<Landmark> kpts)
{
    if (kpts.size() != 5)
    {
        return cv::Mat();
    }

    // 将关键点转换为浮点型
    std::vector<cv::Point2f> src_points;
    for (const auto& pt : kpts)
    {
        src_points.push_back(cv::Point2f(static_cast<float>(pt.x), static_cast<float>(pt.y)));
    }

    // 目标对齐点（标准5点模板，112x112尺寸）
    std::vector<cv::Point2f> dst_points = {
        cv::Point2f(38.2946f, 51.6963f), // 左眼
        cv::Point2f(73.5318f, 51.5014f), // 右眼
        cv::Point2f(56.0252f, 71.7366f), // 鼻尖
        cv::Point2f(41.5493f, 92.3655f), // 左嘴角
        cv::Point2f(70.7299f, 92.2041f)  // 右嘴角
    };

    // 计算相似变换矩阵
    cv::Mat trans_mat = similarTransform(src_points, dst_points);

    // 变换图像
    cv::Mat aligned_img;
    cv::warpAffine(face_crop_img, aligned_img, trans_mat, cv::Size(112, 112),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    return aligned_img;
}

ErrorCode FaceRecognizeIthm::Preprocess(const cv::Mat& image,
                                        int input_w,
                                        int input_h,
                                        PreprocessResult* result, bool NCHW)
{
    if (!result)
    {
        return ErrorCode::kInvalidArgument;
    }
    result->orig_w = image.cols;
    result->orig_h = image.rows;
    cv::Mat align_img = alignment_1(image, result->landmark);
    if (align_img.empty()) return ErrorCode::kInternal;

    result->input.shape = backend_->Inputs[0].shape;

    cv::Mat float_img;
    if (result->input.type == hh::core::InputDateType::FLOAT32)
    {
        align_img.convertTo(float_img, CV_32F, 1.0 / 255.0);
        if (NCHW)
        {
            // result->input.resize(static_cast<size_t>(input_w * input_h * 3));
            result->input.buff = (void*)malloc(input_w * input_h * 3 * sizeof(float));
            result->input.size = input_w * input_h * 3 * sizeof(float);
            float* result_data = (float*)result->input.buff;
            std::vector<cv::Mat> chw(3);
            for (int i = 0; i < 3; ++i)
            {
                chw[i] = cv::Mat(input_h, input_w, CV_32F,
                                 result_data + static_cast<size_t>(i) * input_h * input_w);
            }
            cv::split(float_img, chw);
        }
        else
        {
            float* data = (float*)float_img.data;
            // result->input.resize(static_cast<size_t>(input_w * input_h * 3));
            result->input.buff = (void*)malloc(input_w * input_h * 3 * sizeof(float));
            result->input.size = input_w * input_h * 3 * sizeof(float);
            memcpy(result->input.buff, (void*)float_img.data, float_img.total() * float_img.channels() * sizeof(float));
        }
    }
    else if (result->input.type == hh::core::InputDateType::UINT8)
    {
        if (NCHW)
        {
            // result->input.resize(static_cast<size_t>(input_w * input_h * 3));
            result->input.buff = (void*)malloc(input_w * input_h * 3);
            result->input.size = input_w * input_h * 3;
            uint8_t* result_data = (uint8_t*)result->input.buff;
            std::vector<cv::Mat> chw(3);
            for (int i = 0; i < 3; ++i)
            {
                chw[i] = cv::Mat(input_h, input_w, CV_8U,
                                 result_data + static_cast<size_t>(i) * input_h * input_w);
            }
            cv::split(align_img, chw);
        }
        else
        {
            uint8_t* data = (uint8_t*)float_img.data;
            // result->input.resize(static_cast<size_t>(input_w * input_h * 3));
            result->input.buff = (void*)malloc(input_w * input_h * 3);
            result->input.size = input_w * input_h * 3;
            memcpy(result->input.buff, (void*)align_img.data, align_img.total() * align_img.channels());
        }
    }
    result->release = [](hh::core::InputData input) {
        free(input.buff);
    };

    return ErrorCode::kOk;
}

ErrorCode FaceRecognizeIthm::Postprocess(const float* x_data, std::vector<std::vector<float> >* features)
{
    if (!x_data || !features)
    {
        return ErrorCode::kInvalidArgument;
    }

    // 解析输出
    float* feature_data = (float*)x_data; // [1,512]
    int feature_dim = 512;

    // 1. 计算L2范数
    float norm = 0.0f;
    for (int i = 0; i < feature_dim; i++)
    {
        norm += feature_data[i] * feature_data[i];
    }
    norm = std::sqrt(norm);

    features->clear();
    features->emplace_back();
    for (int i = 0; i < feature_dim; i++)
    {
        (*features)[0].push_back(feature_data[i] / norm);
    }
    return ErrorCode::kOk;
}

// 初始化模型
ErrorCode FaceRecognizeIthm::Initialize(const RuntimeConfig& runtime)
{
    if (initialized_)
    {
        return ErrorCode::kAlreadyExists;
    }

    if (config_.input_width <= 0 || config_.input_height <= 0)
    {
        return ErrorCode::kInvalidArgument;
    }

    model_path_ = config_.model_path;
    if (model_path_.empty() && !config_.model_mem.data)
    {
        return ErrorCode::kInvalidArgument;
    }

    ErrorCode code = InitializeBackend();

    if (code == ErrorCode::kOk)
    {
        initialized_ = true;
        if(!model_path_.empty())
            HH_LOG_INFO(sModuleName + "initialized: " + model_path_);
        else if(config_.model_mem.data)
            HH_LOG_INFO(sModuleName + "initialized with memory");
    }
    input_shape_ = backend_->Inputs[0].shape;
    return code;
}

// 推理模型
ErrorCode FaceRecognizeIthm::Run(const DataPacket& input, DataPacket* output)
{
    if (!initialized_)
    {
        return ErrorCode::kNotInitialized;
    }
    if (!output)
    {
        return ErrorCode::kInvalidArgument;
    }
    cv::Mat bgr;
    ErrorCode code = common::ToBgrMat(input.image, &bgr);
    if (code != ErrorCode::kOk)
    {
        return code;
    }
    // auto& p = input.value.at("Landmark");
    auto _p = hh::GetVariantValue<std::vector<Landmark> >(input.value, "Landmark");
    if (!_p) return ErrorCode::kInternal;
    output->value["Landmark"] = *_p;
    code = RunBackend(bgr, output);

    if (code != ErrorCode::kOk)
    {
        return code;
    }

    output->image = input.image;
    output->meta = input.meta;
    output->meta["model"] = model_path_;
    return ErrorCode::kOk;
}

// private:
// 初始化Backend
ErrorCode FaceRecognizeIthm::InitializeBackend()
{
    core::BackendConfig backend_config;
    backend_config.model_path = model_path_;
    backend_config.type = config_.backend;
    backend_config.model_opt = config_.model_option;
    backend_config.model_mem = config_.model_mem;
    //         if (config_.backend == hh::Backend::kOnnxRuntime)
    //         {
    // #if HH_BACKEND_ONNX
    //             backend_config.type = core::BackendType::kOnnxRuntime;
    // #else
    //             return ErrorCode::kUnavailable;
    // #endif
    //         }
    //         else if (config_.backend == hh::Backend::kTflite)
    //         {
    // #if HH_BACKEND_TFLITE
    //             backend_config.type = core::BackendType::kTflite;
    // #else
    //             return ErrorCode::kUnavailable;
    // #endif
    //         }
    //         else
    //         {
    //             return ErrorCode::kInvalidArgument;
    //         }

    backend_ = core::CreateBackend(backend_config);
    if (!backend_)
    {
        return ErrorCode::kUnavailable;
    }
    return backend_->Initialize(backend_config);
}

ErrorCode FaceRecognizeIthm::RunBackend(const cv::Mat& image,
                                        DataPacket* output)
{
    if (!backend_)
    {
        return ErrorCode::kNotInitialized;
    }
    auto _p = hh::GetVariantValue<std::vector<Landmark> >(output->value, "Landmark");
    if (!_p) return ErrorCode::kInternal;
    PreprocessResult prep;
    prep.landmark = *_p;
    bool NCHW = true;
    int width = backend_->Inputs[0].shape[3], height = backend_->Inputs[0].shape[2];
    if (backend_->Inputs[0].shape[3] == 3)
    {
        NCHW = false;
        width = backend_->Inputs[0].shape[2];
        height = backend_->Inputs[0].shape[1];
    }
    if (config_.backend == hh::Backend::kCoreML) prep.input.type = core::InputDateType::UINT8;
    ErrorCode code = Preprocess(image, width, height, &prep, NCHW);
    if (code != ErrorCode::kOk)
    {
        return code;
    }

    std::vector<core::Tensor> outputs;
    code = backend_->Run({prep.input}, &outputs);
    if (code != ErrorCode::kOk)
    {
        return code;
    }
    if (outputs.empty())
    {
        return ErrorCode::kInternal;
    }
    const auto& out0 = outputs[0];
    if (!out0.data)
    {
        return ErrorCode::kInternal;
    }
    std::vector<Feature> feature;
    if (auto postcore = Postprocess((const float*)out0.data, &feature); postcore != ErrorCode::kOk)
        return postcore;
    output->value["Feature"] = feature;
    return ErrorCode::kOk;
}

float FaceRecognize::post_face_compare_single(std::vector<float> face_base_features, std::vector<float> face_pred_features)
{
    // return euclidean_distance(face_base_features,face_pred_features);
    //计算特征比对score
    float score = 0.0;

    for (int i = 0; i < face_base_features.size(); ++i)
    {
        score += face_base_features[i] * face_pred_features[i];
    }
    // 余弦相似度
    // LOGI("测试精度为：%f", score);

    return score;
}

int FaceRecognize::face_getfeature(const cv::Mat& image, hh::internal::FaceBoxInfo boxlandmarks, std::vector<float>& face_features)
{
    DataPacket output;
    output.value["Landmark"] = CVLandm2VecLandm(boxlandmarks.landmark5);
    auto _p = hh::GetVariantValue<std::vector<Landmark> >(output.value, "Landmark");
    if (!_p) return (int)ErrorCode::kInternal;
    cv::Mat result = alignment_1(image, *_p);
    ErrorCode code = RunBackend(result, &output);
    if (code != ErrorCode::kOk)
    {
        return (int)code;
    }
    auto _pf = hh::GetVariantValue<std::vector<Feature> >(output.value, "Feature");
    if (!_pf) return (int)ErrorCode::kInternal;
    face_features = (*_pf)[0];
    return (int)code;
}

//     FaceRecognizeConfig config_;
//     std::string model_path_;
//     bool initialized_ = false;

//     std::unique_ptr<core::IInferenceBackend> backend_;
//     std::vector<int64_t> input_shape_;
//     std::string sDefaultModelName = "facereg.onnx";
//     std::string sModuleName = "FaceRecognizeIthm";
// };
} // namespace internal
} // namespace hh
#endif

namespace hh {
namespace internal {

static ErrorCode CreateFaceRecognizeFactory(const AlgorithmSpec& spec,
                                            const RuntimeConfig& runtime,
                                            AlgorithmPtr* out)
{
    if (!out)
    {
        return ErrorCode::kInvalidArgument;
    }
    FaceRecognizeConfig cfg;
    auto backend_it = spec.strings.find("backend");
    if (backend_it != spec.strings.end())
    {
        std::string backend = backend_it->second;
        for (char& ch : backend)
        {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (backend == "onnxruntime" || backend == "onnx")
        {
            cfg.backend = hh::Backend::kOnnxRuntime;
        }
        else if (backend == "tflite")
        {
            cfg.backend = hh::Backend::kTflite;
        }
        else if(backend == "coreml"){
        cfg.backend = hh::Backend::kCoreML;
        } else if(backend == "mslite"){
        cfg.backend = hh::Backend::kMSlite;
        } 
        else
        {
            return ErrorCode::kInvalidArgument;
        }
    }
    auto mp_it = spec.strings.find("model_path");
    auto model_pattern = spec.strings.find("model_pattern");
    if (mp_it != spec.strings.end())
    {
        cfg.model_path = mp_it->second;
    }
    else if(model_pattern!=spec.strings.end()){
        if(spec.model_mem.find(model_pattern->second)!=spec.model_mem.end()){
        std::string mpattarn_name = static_cast<std::string>(model_pattern->second);
        cfg.model_mem = spec.model_mem.at(mpattarn_name);
        }
    }

    auto w_it = spec.numbers.find("input_width");
    if (w_it != spec.numbers.end())
    {
        cfg.input_width = static_cast<int>(w_it->second);
    }
    auto h_it = spec.numbers.find("input_height");
    if (h_it != spec.numbers.end())
    {
        cfg.input_height = static_cast<int>(h_it->second);
    }

    auto Cache_name = spec.strings.find("Cache_name");
    if (Cache_name != spec.strings.end())
        cfg.model_option.cache_name = static_cast<std::string>(Cache_name->second);

    auto Cache_path = spec.strings.find("Cache_path");
    if (Cache_path != spec.strings.end())
        cfg.model_option.cache_path = static_cast<std::string>(Cache_path->second);

    auto Cache_version = spec.strings.find("Cache_version");
    if (Cache_version != spec.strings.end())
        cfg.model_option.cache_version = static_cast<std::string>(Cache_version->second);

    auto Encrypted = spec.booleans.find("Encrypted");
    if (Encrypted != spec.booleans.end())
        cfg.model_option.is_encrypt = static_cast<bool>(Encrypted->second);

    auto Devices = spec.strings.find("Devices");
    if (Devices != spec.strings.end())
    {
        if (Devices->second == "CPU")
        {
            cfg.model_option.device = hh::Dev::CPU;
        }
        else if (Devices->second == "GPU")
        {
            cfg.model_option.device = hh::Dev::GPU;
        }
        else if (Devices->second == "NPU")
        {
            cfg.model_option.device = hh::Dev::NPU;
        }
    }
#if defined(__ANDROID__)
    cfg.model_option.mgr = runtime.mgr;
#endif

    *out = CreateFaceRecognize(cfg);
    if (!*out)
    {
        return ErrorCode::kUnavailable;
    }
    return ErrorCode::kOk;
}

AlgorithmPtr CreateFaceRecognize(const FaceRecognizeConfig& config)
{
    return std::make_unique<FaceRecognizeIthm>(config);
}

HH_REGISTER_BUILTIN_FACTORY("FaceRecognizeIthm", CreateFaceRecognizeFactory);

void ForceLinkFaceRecognizeBuiltinFactory()
{
}

} // namespace internal
} // namespace hh
