/**
 * TensorRT Inference Engine Implementation
 */

#include "tensorrt_inference.h"
#include <fstream>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace clidd {

Logger TensorRTEngine::logger_;

bool TensorRTEngine::load_engine(const std::string& engine_path) {
    std::cout << "Loading TensorRT engine: " << engine_path << std::endl;
    
    // Read engine file
    std::ifstream file(engine_path, std::ios::binary);
    if (!file) {
        std::cerr << "ERROR: Could not open engine file: " << engine_path << std::endl;
        return false;
    }
    
    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();
    
    // Deserialize engine
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        std::cerr << "ERROR: Failed to create TensorRT runtime" << std::endl;
        return false;
    }
    
    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) {
        std::cerr << "ERROR: Failed to deserialize engine" << std::endl;
        return false;
    }
    
    // Create execution context
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        std::cerr << "ERROR: Failed to create execution context" << std::endl;
        return false;
    }
    
    // Create CUDA stream
    cudaStreamCreate(&stream_);
    
    // Allocate buffers
    allocate_buffers();
    
    std::cout << "✓ TensorRT engine loaded successfully" << std::endl;
    std::cout << "  Inputs: " << engine_->getNbIOTensors() << std::endl;
    
    return true;
}

void TensorRTEngine::allocate_buffers() {
    // Fixed input size: [1, 3, 480, 640]
    size_t input_size = 1 * 3 * 480 * 640 * sizeof(float);
    
    // Outputs:
    // score_map: [1, 1, 480, 640]
    // feat1: [1, 240, 320, 16] (NHWC)
    // feat2: [1, 60, 80, 32] (NHWC)
    // feat3: [1, 15, 20, 48] (NHWC)
    size_t score_map_size = 1 * 1 * 480 * 640 * sizeof(float);
    size_t feat1_size = 1 * 240 * 320 * 16 * sizeof(float);
    size_t feat2_size = 1 * 60 * 80 * 32 * sizeof(float);
    size_t feat3_size = 1 * 15 * 20 * 48 * sizeof(float);
    
    cudaMalloc(&d_input_, input_size);
    cudaMalloc(&d_score_map_, score_map_size);
    cudaMalloc(&d_feat1_, feat1_size);
    cudaMalloc(&d_feat2_, feat2_size);
    cudaMalloc(&d_feat3_, feat3_size);
}

void TensorRTEngine::free_buffers() {
    if (d_input_) cudaFree(d_input_);
    if (d_score_map_) cudaFree(d_score_map_);
    if (d_feat1_) cudaFree(d_feat1_);
    if (d_feat2_) cudaFree(d_feat2_);
    if (d_feat3_) cudaFree(d_feat3_);
    
    d_input_ = nullptr;
    d_score_map_ = nullptr;
    d_feat1_ = nullptr;
    d_feat2_ = nullptr;
    d_feat3_ = nullptr;
}

cv::Mat TensorRTEngine::preprocess_image(const cv::Mat& image) {
    // Resize to 640x480
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(640, 480));
    
    // Convert BGR to RGB
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    
    // Convert to float and normalize to [0, 1]
    cv::Mat float_img;
    rgb.convertTo(float_img, CV_32FC3, 1.0 / 255.0);
    
    return float_img;
}

bool TensorRTEngine::infer(
    const cv::Mat& image,
    std::vector<float>& score_map,
    std::vector<float>& feat1,
    std::vector<float>& feat2,
    std::vector<float>& feat3
) {
    // Preprocess image
    cv::Mat processed = preprocess_image(image);
    
    // Convert HWC to CHW
    std::vector<cv::Mat> channels(3);
    cv::split(processed, channels);
    
    std::vector<float> input_data;
    input_data.reserve(3 * 480 * 640);
    for (int c = 0; c < 3; ++c) {
        input_data.insert(input_data.end(), 
                         (float*)channels[c].data, 
                         (float*)channels[c].data + 480 * 640);
    }
    
    // Copy input to device
    cudaMemcpyAsync(d_input_, input_data.data(), 
                    input_data.size() * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);
    
    // Set tensor addresses
    const char* input_name = engine_->getIOTensorName(0);
    const char* score_map_name = engine_->getIOTensorName(1);
    const char* feat1_name = engine_->getIOTensorName(2);
    const char* feat2_name = engine_->getIOTensorName(3);
    const char* feat3_name = engine_->getIOTensorName(4);
    
    context_->setTensorAddress(input_name, d_input_);
    context_->setTensorAddress(score_map_name, d_score_map_);
    context_->setTensorAddress(feat1_name, d_feat1_);
    context_->setTensorAddress(feat2_name, d_feat2_);
    context_->setTensorAddress(feat3_name, d_feat3_);
    
    // Execute inference with timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start, stream_);
    bool status = context_->enqueueV3(stream_);
    cudaEventRecord(stop, stream_);
    
    cudaStreamSynchronize(stream_);
    
    if (!status) {
        std::cerr << "ERROR: Inference failed" << std::endl;
        return false;
    }
    
    // Calculate inference time
    cudaEventElapsedTime(&inference_time_ms_, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Copy outputs back to host
    score_map.resize(1 * 1 * 480 * 640);
    feat1.resize(1 * 240 * 320 * 16);
    feat2.resize(1 * 60 * 80 * 32);
    feat3.resize(1 * 15 * 20 * 48);
    
    cudaMemcpyAsync(score_map.data(), d_score_map_, 
                    score_map.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(feat1.data(), d_feat1_, 
                    feat1.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(feat2.data(), d_feat2_, 
                    feat2.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(feat3.data(), d_feat3_, 
                    feat3.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    
    cudaStreamSynchronize(stream_);
    
    return true;
}

TensorRTEngine::~TensorRTEngine() {
    free_buffers();
    if (stream_) {
        cudaStreamDestroy(stream_);
    }
}

// Keypoint extraction implementation
std::vector<Keypoint> extract_keypoints(
    const float* score_map,
    int width,
    int height,
    int top_k,
    int radius,
    float score_thresh
) {
    std::vector<Keypoint> candidates;
    
    // Find local maxima with NMS
    for (int y = radius; y < height - radius; ++y) {
        for (int x = radius; x < width - radius; ++x) {
            float center_score = score_map[y * width + x];
            
            // Score threshold
            if (center_score <= score_thresh) continue;
            
            // Check if local maximum (NMS)
            bool is_max = true;
            for (int dy = -radius; dy <= radius && is_max; ++dy) {
                for (int dx = -radius; dx <= radius && is_max; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int ny = y + dy;
                    int nx = x + dx;
                    if (score_map[ny * width + nx] > center_score) {
                        is_max = false;
                    }
                }
            }
            
            if (is_max) {
                candidates.push_back({static_cast<float>(x), 
                                     static_cast<float>(y), 
                                     center_score});
            }
        }
    }
    
    // Sort by score (descending)
    std::sort(candidates.begin(), candidates.end(), 
              [](const Keypoint& a, const Keypoint& b) {
                  return a.score > b.score;
              });
    
    // Keep top-k
    if (top_k > 0 && candidates.size() > static_cast<size_t>(top_k)) {
        candidates.resize(top_k);
    }
    
    return candidates;
}

} // namespace clidd
