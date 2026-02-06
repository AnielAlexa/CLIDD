/**
 * CLIDD Keypoint Matching - C++ Implementation
 * 
 * Matches keypoints between two images using CLIDD descriptors.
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
#include <tuple>

const int TARGET_WIDTH = 640;
const int TARGET_HEIGHT = 480;


struct MatchResult {
    std::vector<int> idx1;
    std::vector<int> idx2;
    std::vector<float> scores;
};


/**
 * Load and preprocess image
 */
torch::Tensor load_and_preprocess(const std::string& image_path, cv::Mat& out_resized) {
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + image_path);
    }
    
    cv::resize(img, out_resized, cv::Size(TARGET_WIDTH, TARGET_HEIGHT));
    
    cv::Mat img_rgb;
    cv::cvtColor(out_resized, img_rgb, cv::COLOR_BGR2RGB);
    
    cv::Mat img_float;
    img_rgb.convertTo(img_float, CV_32FC3, 1.0 / 255.0);
    
    auto tensor = torch::from_blob(
        img_float.data,
        {1, TARGET_HEIGHT, TARGET_WIDTH, 3},
        torch::kFloat32
    ).clone();
    
    tensor = tensor.permute({0, 3, 1, 2}).contiguous();
    
    return tensor;
}


/**
 * CLIDD Dual-Softmax Matching
 * Matches descriptors using the CLIDD matching algorithm.
 */
MatchResult match_descriptors(
    const torch::Tensor& desc1,
    const torch::Tensor& desc2,
    float beta = 20.0f,
    float threshold = 0.01f
) {
    MatchResult result;
    
    int n1 = desc1.size(0);
    int n2 = desc2.size(0);
    
    if (n1 == 0 || n2 == 0) {
        return result;
    }
    
    // Cosine similarity (descriptors are already L2 normalized)
    auto dist = torch::mm(desc1, desc2.t());  // [n1, n2]
    
    // Dual-softmax weighting
    dist = torch::exp((dist - 1.0f) * beta);
    
    auto sum1 = dist.sum(1, true);  // [n1, 1]
    auto sum2 = dist.sum(0, true);  // [1, n2]
    
    dist = torch::square(dist) / (sum1 * sum2);
    
    // Find mutual nearest neighbors
    auto nn12 = std::get<1>(dist.max(1));  // [n1] - for each in 1, best match in 2
    auto nn21 = std::get<1>(dist.max(0));  // [n2] - for each in 2, best match in 1
    
    // Check mutual consistency
    auto ids1 = torch::arange(n1, dist.device());
    auto mutual_mask = (ids1 == nn21.index({nn12}));
    
    // Get match indices
    auto matched_ids1 = ids1.index({mutual_mask});
    auto matched_ids2 = nn12.index({mutual_mask});
    
    // Get match scores and filter by threshold
    auto match_scores = dist.index({matched_ids1, matched_ids2});
    auto score_mask = match_scores > threshold;
    
    matched_ids1 = matched_ids1.index({score_mask});
    matched_ids2 = matched_ids2.index({score_mask});
    match_scores = match_scores.index({score_mask});
    
    // Copy to CPU and convert to vectors
    auto ids1_cpu = matched_ids1.to(torch::kCPU, torch::kInt32);
    auto ids2_cpu = matched_ids2.to(torch::kCPU, torch::kInt32);
    auto scores_cpu = match_scores.to(torch::kCPU, torch::kFloat32);
    
    int n_matches = ids1_cpu.size(0);
    result.idx1.resize(n_matches);
    result.idx2.resize(n_matches);
    result.scores.resize(n_matches);
    
    for (int i = 0; i < n_matches; i++) {
        result.idx1[i] = ids1_cpu[i].item<int>();
        result.idx2[i] = ids2_cpu[i].item<int>();
        result.scores[i] = scores_cpu[i].item<float>();
    }
    
    return result;
}


/**
 * Draw matches between two images
 */
cv::Mat draw_matches(
    const cv::Mat& img1,
    const cv::Mat& img2,
    const torch::Tensor& kpts1,
    const torch::Tensor& kpts2,
    const MatchResult& matches
) {
    int h1 = img1.rows, w1 = img1.cols;
    int h2 = img2.rows, w2 = img2.cols;
    
    cv::Mat out(std::max(h1, h2), w1 + w2, CV_8UC3);
    img1.copyTo(out(cv::Rect(0, 0, w1, h1)));
    img2.copyTo(out(cv::Rect(w1, 0, w2, h2)));
    
    auto kpts1_cpu = kpts1.to(torch::kCPU);
    auto kpts2_cpu = kpts2.to(torch::kCPU);
    
    // Draw matches
    std::srand(42);  // Reproducible colors
    for (size_t i = 0; i < matches.idx1.size(); i++) {
        int i1 = matches.idx1[i];
        int i2 = matches.idx2[i];
        
        float x1 = kpts1_cpu[i1][0].item<float>();
        float y1 = kpts1_cpu[i1][1].item<float>();
        float x2 = kpts2_cpu[i2][0].item<float>() + w1;
        float y2 = kpts2_cpu[i2][1].item<float>();
        
        cv::Scalar color(std::rand() % 256, std::rand() % 256, std::rand() % 256);
        
        cv::line(out, cv::Point(x1, y1), cv::Point(x2, y2), color, 1, cv::LINE_AA);
        cv::circle(out, cv::Point(x1, y1), 4, color, -1);
        cv::circle(out, cv::Point(x2, y2), 4, color, -1);
    }
    
    // Add text
    std::string text = "Matches: " + std::to_string(matches.idx1.size());
    cv::putText(out, text, cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
    
    return out;
}


int main(int argc, char* argv[]) {
    try {
        std::string base_dir = "..";
        if (argc > 1) {
            base_dir = argv[1];
        }
        
        std::string model_path = "clidd_m64_full.pt";
        std::string img1_path = base_dir + "/image2.png";
        std::string img2_path = base_dir + "/image3.png";
        std::string output_dir = base_dir + "/cpp_output";
        
        // Create output directory
        std::system(("mkdir -p " + output_dir).c_str());
        
        // Set device
        torch::Device device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
        std::cout << "Using device: " << (device.is_cuda() ? "CUDA" : "CPU") << std::endl;
        
        // Load model
        std::cout << "Loading model: " << model_path << std::endl;
        torch::jit::script::Module model = torch::jit::load(model_path);
        model.to(device);
        model.eval();
        
        // Process image 1
        std::cout << "\nProcessing: image2.png" << std::endl;
        cv::Mat img1_resized;
        auto input1 = load_and_preprocess(img1_path, img1_resized);
        input1 = input1.to(device);
        
        std::vector<torch::jit::IValue> inputs1;
        inputs1.push_back(input1);
        auto outputs1 = model.forward(inputs1).toTuple();
        
        auto kpts1 = outputs1->elements()[0].toTensor();
        auto scores1 = outputs1->elements()[1].toTensor();
        auto desc1 = outputs1->elements()[2].toTensor();
        
        std::cout << "  Keypoints: " << kpts1.size(0) << std::endl;
        std::cout << "  Descriptors: [" << desc1.size(0) << ", " << desc1.size(1) << "]" << std::endl;
        
        // Process image 2
        std::cout << "\nProcessing: image3.png" << std::endl;
        cv::Mat img2_resized;
        auto input2 = load_and_preprocess(img2_path, img2_resized);
        input2 = input2.to(device);
        
        std::vector<torch::jit::IValue> inputs2;
        inputs2.push_back(input2);
        auto outputs2 = model.forward(inputs2).toTuple();
        
        auto kpts2 = outputs2->elements()[0].toTensor();
        auto scores2 = outputs2->elements()[1].toTensor();
        auto desc2 = outputs2->elements()[2].toTensor();
        
        std::cout << "  Keypoints: " << kpts2.size(0) << std::endl;
        std::cout << "  Descriptors: [" << desc2.size(0) << ", " << desc2.size(1) << "]" << std::endl;
        
        // Match descriptors
        std::cout << "\nMatching with beta=20..." << std::endl;
        auto matches = match_descriptors(desc1, desc2, 20.0f, 0.01f);
        std::cout << "  Found " << matches.idx1.size() << " matches" << std::endl;
        
        if (matches.idx1.size() >= 4) {
            // Try to compute homography for inlier count
            std::vector<cv::Point2f> pts1, pts2;
            auto kpts1_cpu = kpts1.to(torch::kCPU);
            auto kpts2_cpu = kpts2.to(torch::kCPU);
            
            for (size_t i = 0; i < matches.idx1.size(); i++) {
                int i1 = matches.idx1[i];
                int i2 = matches.idx2[i];
                pts1.push_back(cv::Point2f(kpts1_cpu[i1][0].item<float>(), kpts1_cpu[i1][1].item<float>()));
                pts2.push_back(cv::Point2f(kpts2_cpu[i2][0].item<float>(), kpts2_cpu[i2][1].item<float>()));
            }
            
            cv::Mat mask;
            cv::findHomography(pts1, pts2, cv::USAC_MAGSAC, 3.0, mask, 10000, 0.999);
            int inliers = cv::countNonZero(mask);
            std::cout << "  Homography inliers: " << inliers << "/" << matches.idx1.size() << std::endl;
        }
        
        // Draw and save matches
        cv::Mat match_vis = draw_matches(img1_resized, img2_resized, kpts1, kpts2, matches);
        std::string output_path = output_dir + "/cpp_matches_image2_image3.png";
        cv::imwrite(output_path, match_vis);
        std::cout << "\nSaved: " << output_path << std::endl;
        
        std::cout << "\n=== C++ matching complete ===" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
