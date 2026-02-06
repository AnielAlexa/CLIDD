/**
 * CLIDD Keypoint Detection - C++ Implementation with LibTorch
 * 
 * Runs CLIDD M64 model on images and saves keypoint locations.
 * Post-processing (NMS, thresholding, top-k) matches Python implementation.
 */

#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>

// Configuration matching Python
const int TOP_K = 50;
const int NMS_RADIUS = 2;
const float SCORE_THRESH = -5.0f;
const int TARGET_WIDTH = 640;
const int TARGET_HEIGHT = 480;

struct Keypoint {
    float x;
    float y;
    float score;
};

/**
 * MaxPool2D for NMS - matches PyTorch's MaxPool2d(radius * 2 + 1, 1, radius)
 */
torch::Tensor max_pool_nms(const torch::Tensor& score_map, int radius) {
    int kernel_size = radius * 2 + 1;
    return torch::max_pool2d(score_map, {kernel_size, kernel_size}, {1, 1}, {radius, radius});
}

/**
 * Extract keypoints from score map - matches Python implementation
 */
std::vector<Keypoint> extract_keypoints(
    const torch::Tensor& score_map,
    int top_k,
    int radius,
    float score_thresh
) {
    // score_map shape: [1, 1, H, W]
    auto device = score_map.device();
    int H = score_map.size(2);
    int W = score_map.size(3);
    
    // Non-maximum suppression
    auto max_pooled = max_pool_nms(score_map, radius);
    auto detect1 = score_map.eq(max_pooled);
    
    // Exclude border pixels (4 pixels from each edge)
    detect1.index_put_({"...", torch::indexing::Slice(torch::indexing::None, 4), torch::indexing::Slice()}, false);
    detect1.index_put_({"...", torch::indexing::Slice(-4, torch::indexing::None), torch::indexing::Slice()}, false);
    detect1.index_put_({"...", torch::indexing::Slice(), torch::indexing::Slice(torch::indexing::None, 4)}, false);
    detect1.index_put_({"...", torch::indexing::Slice(), torch::indexing::Slice(-4, torch::indexing::None)}, false);
    
    // Score thresholding
    auto detect2 = score_map.gt(score_thresh);
    auto detect = detect1.logical_and(detect2).squeeze(0).squeeze(0);  // [H, W]
    
    // Get keypoint coordinates
    auto indices = detect.nonzero();  // [N, 2] where each row is [y, x]
    
    if (indices.size(0) == 0) {
        return {};
    }
    
    // Get scores at keypoint locations
    auto y_indices = indices.select(1, 0);
    auto x_indices = indices.select(1, 1);
    auto scores = score_map.squeeze(0).squeeze(0).index({y_indices, x_indices});
    
    // Top-k selection
    int n_kpts = indices.size(0);
    if (top_k > 0 && n_kpts > top_k) {
        auto [sorted_scores, sort_idx] = scores.topk(top_k);
        indices = indices.index({sort_idx});
        scores = sorted_scores;
        n_kpts = top_k;
    }
    
    // Convert to CPU and create keypoint list
    auto indices_cpu = indices.to(torch::kCPU);
    auto scores_cpu = scores.to(torch::kCPU);
    
    std::vector<Keypoint> keypoints;
    keypoints.reserve(n_kpts);
    
    for (int i = 0; i < n_kpts; i++) {
        Keypoint kpt;
        kpt.y = indices_cpu[i][0].item<float>();
        kpt.x = indices_cpu[i][1].item<float>();
        kpt.score = scores_cpu[i].item<float>();
        keypoints.push_back(kpt);
    }
    
    return keypoints;
}

/**
 * Load and preprocess image - matches Python preprocessing
 */
torch::Tensor load_and_preprocess(const std::string& image_path, cv::Mat& out_resized) {
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + image_path);
    }
    
    // Resize to target size
    cv::resize(img, out_resized, cv::Size(TARGET_WIDTH, TARGET_HEIGHT));
    
    // Convert BGR to RGB
    cv::Mat img_rgb;
    cv::cvtColor(out_resized, img_rgb, cv::COLOR_BGR2RGB);
    
    // Convert to float and normalize to [0, 1]
    cv::Mat img_float;
    img_rgb.convertTo(img_float, CV_32FC3, 1.0 / 255.0);
    
    // Convert to tensor [1, 3, H, W]
    auto tensor = torch::from_blob(
        img_float.data,
        {1, TARGET_HEIGHT, TARGET_WIDTH, 3},
        torch::kFloat32
    ).clone();  // Clone to own the data
    
    // Permute from [1, H, W, 3] to [1, 3, H, W]
    tensor = tensor.permute({0, 3, 1, 2}).contiguous();
    
    return tensor;
}

/**
 * Save keypoints to JSON file
 */
void save_keypoints_json(
    const std::string& output_path,
    const std::map<std::string, std::vector<Keypoint>>& all_keypoints
) {
    std::ofstream file(output_path);
    file << "{\n";
    
    bool first_image = true;
    for (const auto& [img_name, keypoints] : all_keypoints) {
        if (!first_image) file << ",\n";
        first_image = false;
        
        file << "  \"" << img_name << "\": {\n";
        file << "    \"keypoints\": [\n";
        
        for (size_t i = 0; i < keypoints.size(); i++) {
            file << "      [" << keypoints[i].x << ", " << keypoints[i].y << "]";
            if (i < keypoints.size() - 1) file << ",";
            file << "\n";
        }
        
        file << "    ],\n";
        file << "    \"scores\": [\n";
        
        for (size_t i = 0; i < keypoints.size(); i++) {
            file << "      " << keypoints[i].score;
            if (i < keypoints.size() - 1) file << ",";
            file << "\n";
        }
        
        file << "    ],\n";
        file << "    \"num_keypoints\": " << keypoints.size() << "\n";
        file << "  }";
    }
    
    file << "\n}\n";
    file.close();
    std::cout << "Saved keypoints to: " << output_path << std::endl;
}

/**
 * Visualize keypoints on image
 */
void visualize_keypoints(
    const cv::Mat& image,
    const std::vector<Keypoint>& keypoints,
    const std::string& output_path
) {
    cv::Mat vis = image.clone();
    
    if (keypoints.empty()) {
        cv::imwrite(output_path, vis);
        return;
    }
    
    // Find score range for coloring
    float min_score = keypoints[0].score;
    float max_score = keypoints[0].score;
    for (const auto& kpt : keypoints) {
        min_score = std::min(min_score, kpt.score);
        max_score = std::max(max_score, kpt.score);
    }
    float score_range = max_score - min_score + 1e-6f;
    
    // Draw keypoints
    for (const auto& kpt : keypoints) {
        float norm_score = (kpt.score - min_score) / score_range;
        cv::Scalar color(
            static_cast<int>(255 * (1 - norm_score)),  // B
            0,                                           // G
            static_cast<int>(255 * norm_score)          // R
        );
        cv::circle(vis, cv::Point(static_cast<int>(kpt.x), static_cast<int>(kpt.y)), 3, color, -1);
    }
    
    cv::imwrite(output_path, vis);
    std::cout << "Saved visualization: " << output_path << std::endl;
}

int main(int argc, char* argv[]) {
    try {
        // Determine paths
        std::string base_dir = "..";
        if (argc > 1) {
            base_dir = argv[1];
        }
        
        std::string model_path = "clidd_m64_backbone.pt";
        std::vector<std::string> image_names = {"image2.png", "image3.png"};
        std::string output_dir = base_dir + "/cpp_output";
        
        // Create output directory
        std::system(("mkdir -p " + output_dir).c_str());
        
        // Set device
        torch::Device device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
        std::cout << "Using device: " << (device.is_cuda() ? "CUDA" : "CPU") << std::endl;
        
        // Load model
        std::cout << "Loading TorchScript model: " << model_path << std::endl;
        torch::jit::script::Module model = torch::jit::load(model_path);
        model.to(device);
        model.eval();
        
        // Store all keypoints
        std::map<std::string, std::vector<Keypoint>> all_keypoints;
        
        // Warmup run
        std::cout << "\nWarmup run..." << std::endl;
        {
            cv::Mat img_warmup;
            auto input_warmup = load_and_preprocess(base_dir + "/" + image_names[0], img_warmup);
            input_warmup = input_warmup.to(device);
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_warmup);
            for (int i = 0; i < 10; i++) {
                auto output = model.forward(inputs).toTensor();
                if (device.is_cuda()) torch::cuda::synchronize();
            }
        }
        std::cout << "Warmup complete.\n" << std::endl;
        
        // Process each image
        for (const auto& img_name : image_names) {
            std::string img_path = base_dir + "/" + img_name;
            std::cout << "Processing: " << img_name << std::endl;
            
            // Load and preprocess image
            cv::Mat img_resized;
            auto input_tensor = load_and_preprocess(img_path, img_resized);
            input_tensor = input_tensor.to(device);
            
            // Benchmark: Run 100 times
            std::vector<double> times;
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);
            
            for (int run = 0; run < 100; run++) {
                if (device.is_cuda()) torch::cuda::synchronize();
                auto start = std::chrono::high_resolution_clock::now();
                
                auto output = model.forward(inputs).toTensor();
                
                if (device.is_cuda()) torch::cuda::synchronize();
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
                times.push_back(duration.count() / 1000.0);  // Convert to ms
            }
            
            // Calculate statistics
            double sum = 0, min_t = times[0], max_t = times[0];
            for (double t : times) {
                sum += t;
                min_t = std::min(min_t, t);
                max_t = std::max(max_t, t);
            }
            double mean = sum / times.size();
            
            std::cout << "  Inference time (100 runs):" << std::endl;
            std::cout << "    Mean: " << std::fixed << std::setprecision(2) << mean << " ms" << std::endl;
            std::cout << "    Min:  " << min_t << " ms" << std::endl;
            std::cout << "    Max:  " << max_t << " ms" << std::endl;
            
            // Get final output for keypoint extraction
            auto output = model.forward(inputs).toTensor();
            
            std::cout << "  Output shape: [" << output.size(0) << ", " << output.size(1) 
                      << ", " << output.size(2) << ", " << output.size(3) << "]" << std::endl;
            
            // Extract keypoints
            auto keypoints = extract_keypoints(output, TOP_K, NMS_RADIUS, SCORE_THRESH);
            std::cout << "  Detected " << keypoints.size() << " keypoints" << std::endl;
            
            if (!keypoints.empty()) {
                float min_score = keypoints[0].score;
                float max_score = keypoints[0].score;
                for (const auto& kpt : keypoints) {
                    min_score = std::min(min_score, kpt.score);
                    max_score = std::max(max_score, kpt.score);
                }
                std::cout << "  Score range: [" << min_score << ", " << max_score << "]" << std::endl;
            }
            
            // Store keypoints
            all_keypoints[img_name] = keypoints;
            
            // Visualize
            std::string vis_path = output_dir + "/" + img_name.substr(0, img_name.find_last_of('.')) + "_keypoints.png";
            visualize_keypoints(img_resized, keypoints, vis_path);
        }
        
        // Save all keypoints to JSON
        std::string json_path = output_dir + "/keypoints.json";
        save_keypoints_json(json_path, all_keypoints);
        
        std::cout << "\n=== C++ inference complete ===" << std::endl;
        std::cout << "Results saved to: " << output_dir << "/" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
