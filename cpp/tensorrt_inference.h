/**
 * TensorRT Inference Engine for CLIDD
 * 
 * Optimized inference using TensorRT for the CLIDD backbone model.
 */

#ifndef TENSORRT_INFERENCE_H
#define TENSORRT_INFERENCE_H

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>
#include <iostream>

namespace clidd {

/**
 * TensorRT Logger implementation
 */
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};

/**
 * RAII wrapper for TensorRT resources
 */
template<typename T>
struct TRTDeleter {
    void operator()(T* obj) const {
        if (obj) {
            delete obj;
        }
    }
};

template<typename T>
using TRTUniquePtr = std::unique_ptr<T, TRTDeleter<T>>;

/**
 * TensorRT Inference Engine
 * 
 * Loads a serialized TensorRT engine and performs inference on images.
 */
class TensorRTEngine {
public:
    /**
     * Load TensorRT engine from file
     * 
     * @param engine_path Path to serialized .engine file
     * @return true if successful
     */
    bool load_engine(const std::string& engine_path);
    
    /**
     * Run inference on input image
     * 
     * @param image Input image (640x480 RGB, normalized [0,1])
     * @param score_map Output score map [1, 1, 480, 640]
     * @param feat1 Output feature map 1 [1, 240, 320, 16] (NHWC)
     * @param feat2 Output feature map 2 [1, 60, 80, 32] (NHWC)
     * @param feat3 Output feature map 3 [1, 15, 20, 48] (NHWC)
     * @return true if successful
     */
    bool infer(
        const cv::Mat& image,
        std::vector<float>& score_map,
        std::vector<float>& feat1,
        std::vector<float>& feat2,
        std::vector<float>& feat3
    );
    
    /**
     * Get inference time from last run
     * @return Inference time in milliseconds
     */
    float get_inference_time_ms() const { return inference_time_ms_; }
    
    /**
     * Cleanup resources
     */
    ~TensorRTEngine();

private:
    static Logger logger_;
    
    TRTUniquePtr<nvinfer1::IRuntime> runtime_;
    TRTUniquePtr<nvinfer1::ICudaEngine> engine_;
    TRTUniquePtr<nvinfer1::IExecutionContext> context_;
    
    // CUDA resources
    void* d_input_ = nullptr;
    void* d_score_map_ = nullptr;
    void* d_feat1_ = nullptr;
    void* d_feat2_ = nullptr;
    void* d_feat3_ = nullptr;
    
    cudaStream_t stream_;
    
    // Timing
    float inference_time_ms_ = 0.0f;
    
    // Helper methods
    void allocate_buffers();
    void free_buffers();
    cv::Mat preprocess_image(const cv::Mat& image);
};

/**
 * Keypoint structure
 */
struct Keypoint {
    float x;
    float y;
    float score;
};

/**
 * Extract keypoints from score map
 * 
 * @param score_map Score map data [1, 1, H, W]
 * @param width Image width
 * @param height Image height
 * @param top_k Maximum number of keypoints to extract
 * @param radius NMS radius
 * @param score_thresh Score threshold
 * @return Vector of detected keypoints
 */
std::vector<Keypoint> extract_keypoints(
    const float* score_map,
    int width,
    int height,
    int top_k = 50,
    int radius = 2,
    float score_thresh = -5.0f
);

} // namespace clidd

#endif // TENSORRT_INFERENCE_H
