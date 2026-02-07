/**
 * CLIDD TensorRT Inference Test
 * 
 * Test executable for TensorRT-based keypoint detection.
 */

#include "tensorrt_inference.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <chrono>

using namespace clidd;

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
}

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
            0,                                          // G
            static_cast<int>(255 * norm_score)         // R
        );
        cv::circle(vis, cv::Point(static_cast<int>(kpt.x), static_cast<int>(kpt.y)), 
                   3, color, -1);
    }
    
    cv::imwrite(output_path, vis);
}

int main(int argc, char* argv[]) {
    std::string base_dir = "..";
    if (argc > 1) {
        base_dir = argv[1];
    }
    
    std::string engine_path = "../tensorrt_engines/clidd_backbone_fp16.engine";
    if (argc > 2) {
        engine_path = argv[2];
    }
    
    std::vector<std::string> image_names = {"image2.png", "image3.png"};
    std::string output_dir = base_dir + "/tensorrt_output";
    
    // Create output directory
    std::system(("mkdir -p " + output_dir).c_str());
    
    std::cout << "======================================================\n";
    std::cout << "CLIDD TensorRT Inference Test\n";
    std::cout << "======================================================\n";
    
    // Load TensorRT engine
    TensorRTEngine engine;
    if (!engine.load_engine(engine_path)) {
        std::cerr << "Failed to load TensorRT engine" << std::endl;
        return 1;
    }
    
    std::map<std::string, std::vector<Keypoint>> all_keypoints;
    
    // Process each image
    for (const auto& img_name : image_names) {
        std::string img_path = base_dir + "/" + img_name;
        std::cout << "\nProcessing: " << img_name << std::endl;
        
        // Load image
        cv::Mat image = cv::imread(img_path);
        if (image.empty()) {
            std::cerr << "Failed to load image: " << img_path << std::endl;
            continue;
        }
        
        // Benchmark: warmup + 100 runs
        std::vector<float> score_map, feat1, feat2, feat3;
        
        // Warmup
        for (int i = 0; i < 10; ++i) {
            engine.infer(image, score_map, feat1, feat2, feat3);
        }
        
        // Benchmark
        std::vector<double> times;
        for (int run = 0; run < 100; ++run) {
            auto start = std::chrono::high_resolution_clock::now();
            
            engine.infer(image, score_map, feat1, feat2, feat3);
            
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
        std::cout << "    (TensorRT engine time: " << engine.get_inference_time_ms() << " ms)" << std::endl;
        
        // Extract keypoints from score map
        std::vector<Keypoint> keypoints = extract_keypoints(
            score_map.data(),
            640, 480,
            50,  // top_k
            2,   // radius
            -5.0f  // score_thresh
        );
        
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
        cv::Mat image_resized;
        cv::resize(image, image_resized, cv::Size(640, 480));
        std::string vis_path = output_dir + "/" + img_name.substr(0, img_name.find_last_of('.')) + "_keypoints.png";
        visualize_keypoints(image_resized, keypoints, vis_path);
        std::cout << "  Saved visualization: " << vis_path << std::endl;
    }
    
    // Save all keypoints to JSON
    std::string json_path = output_dir + "/keypoints.json";
    save_keypoints_json(json_path, all_keypoints);
    std::cout << "\nSaved keypoints to: " << json_path << std::endl;
    
    std::cout << "\n======================================================\n";
    std::cout << "TensorRT Inference Complete\n";
    std::cout << "======================================================\n";
    std::cout << "Results saved to: " << output_dir << "/" << std::endl;
    
    return 0;
}
