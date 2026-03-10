    class Reid : public HohemAI::InferTemp
    {
    public:
        float reid_compare_threshold = 0.75;

    public:
        int person_detect(const cv::Mat image, std::vector<PersonBoxInfo>& person_infos);
        void post_person_detect(float* results, float* score, int anchor_num, std::vector<PersonBoxInfo>& person_infos, float scale, float thres = 0.2, float nms_threshold = 0.5);
        int reid_reg(const cv::Mat image, std::vector<PersonBoxInfo> person_box_info, std::string& person_id);
        int reid_reg(const cv::Mat image, PersonBoxInfo person_box_info, std::vector<float>& reid_pred_features);
        int reid_reg(const cv::Mat image, PersonBoxInfo person_box_info, std::vector<float>& reid_pred_features, cv::Mat& crop);
        int reid_reg(const cv::Mat image, std::vector<float>& reid_pred_features);
        float Compare(std::vector<float> origin, std::vector<float> comparison);
    };

    class REID_ONNX : public HohemAI::InferTemp
    {
    protected:
        Error_Code res;

    public:
        static float compare(std::vector<float>& reid_feature,std::vector<float>& n_template_feature);
        int reid_pre_mean(cv::Mat& bgr, cv::Mat& blob,bool is_format=true);
        int reid_model(const cv::Mat& frame, std::vector<float>& reid_model_out_data, std::vector<int64_t>& reid_model_output_shape);
        int reid_classifier(std::vector<float>& reid_model_out, std::vector<int64_t> reid_model_output_shape, std::vector<float>& reid_feature);
    };











#include "face_infer.h"
namespace HohemPersonTracker{

    float REID_ONNX::compare(std::vector<float>& reid_feature,std::vector<float>& n_template_feature) {
        float reid_sim = 0.0;
        float max_n_sim = -1.0;
        for(int i=0;i<reid_feature.size();i++){
            reid_sim += reid_feature[i]*n_template_feature[i];
        }
        if(reid_sim > max_n_sim){
            max_n_sim = reid_sim;
        }

        return max_n_sim;
    }

    int printOutputShapes(const std::vector<std::vector<int64_t>>& output_shape) {
        for (size_t i = 0; i < output_shape.size(); ++i) {
            std::cout << "Output tensor " << i << " shape: [";
            for (size_t j = 0; j < output_shape[i].size(); ++j) {
                std::cout << output_shape[i][j];
                if (j < output_shape[i].size() - 1) {
                    std::cout << ", ";
                }
            }
            std::cout << "]" << std::endl;
        }
        return 0;
    }

    int REID_ONNX::reid_pre_mean(cv::Mat& bgr, cv::Mat &blob,bool is_format) {
        // 1.归一化 [0,255] -> [0,1] 并转为float32
        cv::Mat image;
        bgr.convertTo(image, CV_32FC3, 1.0 / 255.0); // 等效于Python的 /255.0

        cv::cvtColor(image,image,cv::COLOR_BGR2RGB);

        // 2.定义mean和std (BGR顺序)
        cv::Scalar mean(0.485, 0.456, 0.406); // 注意OpenCV默认BGR顺序，与Python的RGB相反
        cv::Scalar std(0.229, 0.224, 0.225);

        // 3.标准化: (image - mean) / std
        cv::subtract(image, mean, image); // image -= mean
        cv::divide(image, std, image);    // image /= std

        // 4.生成blob (注意尺寸需与模型输入匹配)
        if(is_format) {
            blob = cv::dnn::blobFromImage(
                    image,
                    1.0,                          // 缩放因子(已手动归一化，此处设为1)
                    cv::Size(bgr.cols, bgr.rows), // 图像尺寸
                    cv::Scalar(),                 // 均值(已手动处理，此处设为0)
                    false,                         // 交换RB通道(若模型需要RGB输入)
                    false                         // 不裁剪
            );
        }
        else
            blob = image;


        return res.SUCCESS;
    }

    int REID_ONNX::reid_model(const cv::Mat& frame, std::vector<float>& reid_model_out_data, std::vector<int64_t>& reid_model_output_shape) {
        int top,left;
        if(frame.empty()) return res.INPUT_DATA_ERROR;
        cv::Mat bgr, prep;
        int imgw = frame.cols, imgh = frame.rows;

        float scale = 1;
        if(input_shape[0][1] == 3)
            scale = HohemAI::letterbox(frame,bgr,input_shape[0][3],input_shape[0][2],top,left);
        else
            scale = HohemAI::letterbox(frame,bgr,input_shape[0][2],input_shape[0][1],top,left);

        // float scale = HohemAI::letterbox(frame, bgr, input_shape[0][3], input_shape[0][2], top, left);

        std::vector<std::vector<float>> outputTensors;
        int _res = 0;
#if defined(__APPLE__)
        // cv::resize(bgr,bgr,cv::Size(input_shape[0][3], input_shape[0][2]));
        _res = infer(bgr, outputTensors);
#elif defined(__RKNN__)
        HohemAI::InputData inputdata;
        inputdata.buff = bgr.data;
        inputdata.size = input_shape[0][1]*input_shape[0][2]*input_shape[0][3];
        inputdata.shape = input_shape[0];
        _res = infer(inputdata, outputTensors);


#elif defined(__TFLITE__)
        //        reid_pre_mean(bgr, prep,false);
        cv::Mat image;
        bgr.convertTo(image, CV_32FC3,1./255.);
       cv::cvtColor(image,image,cv::COLOR_BGR2RGB);

        // 2.定义mean和std (BGR顺序)
        cv::Scalar mean(0.485, 0.456, 0.406); // 注意OpenCV默认BGR顺序，与Python的RGB相反
        cv::Scalar std(0.229, 0.224, 0.225);

        // 3.标准化: (image - mean) / std
        cv::subtract(image, mean, image); // image -= mean
        cv::divide(image, std, image);    // image /= std

        HohemAI::InputData inputdata;
        inputdata.buff = image.data;
        inputdata.size = input_shape[0][0]*input_shape[0][1]*input_shape[0][2]*input_shape[0][3]*sizeof(float);
        inputdata.shape = input_shape[0];
        _res = infer(inputdata,outputTensors);
        // _res = infer((float*)(image.data), outputTensors);
#else
        reid_pre_mean(bgr, prep);
        // prep = cv::dnn::blobFromImage(bgr, 1, cv::Size(bgr.cols, bgr.rows),cv::Scalar(0,0,0), true, false);

        HohemAI::InputData inputdata;
        inputdata.buff = prep.data;
        inputdata.size = sizeof(float);
        for(auto v:input_shape[0])
            inputdata.size *= v;
        inputdata.shape = input_shape[0];
        _res = infer(inputdata, outputTensors);
#endif
        if (_res != res.SUCCESS) return _res;

        reid_model_out_data = outputTensors[0];
        reid_model_output_shape = output_shape[0];
        // printOutputShapes(output_shape);//Output tensor 0 shape: [1, 512, 16, 8]

        // int index = 0 * (512 * 16 * 8) + 10 * (16 * 8) + 5 * 8 + 3;
        // std::cout << "model:" << reid_model_out_data[index] << std::endl;  

        return res.SUCCESS;
    }

    int REID_ONNX::reid_classifier(std::vector<float>& reid_model_data_out, std::vector<int64_t> reid_model_output_shape, std::vector<float>& reid_feature) {

        cv::Mat bgr;
        std::vector<std::vector<float> > outputTensors;
        int _res = 0;
#if defined(__APPLE__)
        _res = infer(bgr, outputTensors);
#elif defined(__RKNN__)
        HohemAI::InputData inputdata;
        inputdata.buff = bgr.data;
        inputdata.size = input_shape[0][1]*input_shape[0][2]*input_shape[0][3];
        inputdata.shape = input_shape[0];
        _res = infer(inputdata, outputTensors);

#elif defined(__TFLITE__)
        HohemAI::InputData inputdata;
        inputdata.buff = reid_model_data_out.data();
        inputdata.size = sizeof(float);
        for(int i = 0;i<input_shape[0].size();i++)
            inputdata.size *= input_shape[0][i];
        inputdata.shape = input_shape[0];
        _res = infer(inputdata,outputTensors);
        // _res = infer(reid_model_data_out.data(), outputTensors);
#else
        // cv::Mat prep = cv::dnn::blobFromImage(bgr, 1. / 255., cv::Size(bgr.cols, bgr.rows), cv::Scalar(), true, false);
        HohemAI::InputData inputdata;
        inputdata.buff = &reid_model_data_out[0];
        inputdata.size = sizeof(float);
        for(auto v:reid_model_output_shape)
            inputdata.size *= v;
        inputdata.shape = reid_model_output_shape;
        _res = infer(inputdata, outputTensors);
#endif
        if (_res != res.SUCCESS) return _res;

        float* reid_classifier_out = &outputTensors[0][0];
        // printOutputShapes(output_shape);//Output tensor 0 shape: [1, 512]
        std::vector<float> norm_feature(reid_classifier_out, reid_classifier_out + output_shape[0][1]);
        // for(int i = 0;i < 5; i++)
        //     std::cout << norm_feature[i] << std::endl;
        reid_feature = norm_feature;

        return res.SUCCESS;
    }
}
