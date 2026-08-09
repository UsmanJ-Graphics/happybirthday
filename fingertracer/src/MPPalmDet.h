// MPPalmDet.h
//
// C++ port of opencv/opencv_zoo's palm_detection_mediapipe (mp_palmdet.py).
// Runs the SSD-style palm detector and returns, per detected palm:
//   - a bounding box
//   - 7 palm keypoints (wrist, index/middle/ring/pinky MCP, thumb CMC, thumb MCP)
//   - a confidence score
// Each detection is packed as an 18-float array matching exactly what
// MPHandPose::infer() expects as its "palm" argument.

#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

struct PalmDetection {
    cv::Point2f bboxTopLeft;
    cv::Point2f bboxBottomRight;
    std::array<cv::Point2f, 7> landmarks;
    float score = 0.f;

    // Pack into the 18-float layout MPHandPose::infer() consumes.
    std::array<float, 18> toHandPoseInput() const {
        std::array<float, 18> out{};
        out[0] = bboxTopLeft.x;
        out[1] = bboxTopLeft.y;
        out[2] = bboxBottomRight.x;
        out[3] = bboxBottomRight.y;
        for (int i = 0; i < 7; ++i) {
            out[4 + i * 2] = landmarks[i].x;
            out[4 + i * 2 + 1] = landmarks[i].y;
        }
        return out;
    }
};

class MPPalmDet {
public:
    MPPalmDet(const std::string& modelPath, float nmsThreshold = 0.3f, float scoreThreshold = 0.5f,
               int topK = 5000, int backendId = 0, int targetId = 0);

    void setBackendAndTarget(int backendId, int targetId);

    std::vector<PalmDetection> infer(const cv::Mat& image);

private:
    cv::Mat preprocess(const cv::Mat& image, cv::Point2i& padBias, float& ratio) const;
    std::vector<PalmDetection> postprocess(const std::vector<cv::Mat>& outputs, cv::Size originalSize,
                                            const cv::Point2i& padBias) const;

    std::string model_path_;
    float nms_threshold_;
    float score_threshold_;
    int top_k_;
    int backend_id_;
    int target_id_;
    cv::Size input_size_;  // 192x192
    cv::dnn::Net model_;
};
