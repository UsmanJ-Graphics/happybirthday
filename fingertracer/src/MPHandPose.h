// MPHandPose.h
//
// Public API for the hand-landmark stage of the MediaPipe hands pipeline
// (opencv/opencv_zoo handpose_estimation_mediapipe). Takes a palm detection
// (bbox + 7 palm keypoints, produced by MPPalmDet) and an image, and returns
// 21 3D hand landmarks in image coordinates.
//
// Landmark index layout (standard MediaPipe hand topology):
//   0 wrist
//   1-4   thumb  (CMC, MCP, IP, TIP)
//   5-8   index  (MCP, PIP, DIP, TIP)
//   9-12  middle (MCP, PIP, DIP, TIP)
//   13-16 ring   (MCP, PIP, DIP, TIP)
//   17-20 pinky  (MCP, PIP, DIP, TIP)
// The index fingertip used for tracing is landmark 8.

#pragma once

#include <array>
#include <optional>
#include <string>

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

struct HandPoseResult {
    cv::Point2f bboxTopLeft;
    cv::Point2f bboxBottomRight;
    std::array<cv::Point3f, 21> landmarks;       // screen-space (image pixel xy, relative depth z)
    std::array<cv::Point3f, 21> landmarksWorld;   // metric, wrist-relative
    float handedness = 0.f;  // 0 = left, 1 = right
    float confidence = 0.f;
};

class MPHandPose {
public:
    MPHandPose(const std::string& modelPath, float confThreshold = 0.8f, int backendId = 0, int targetId = 0);

    void setBackendAndTarget(int backendId, int targetId);

    // palm: [bboxTL.x, bboxTL.y, bboxBR.x, bboxBR.y, then 7 (x,y) palm keypoints] = 18 floats.
    // This is exactly MPPalmDet's per-detection output layout (minus the trailing score).
    std::optional<HandPoseResult> infer(const cv::Mat& image, const std::array<float, 18>& palm);

private:
    struct CropResult {
        cv::Mat image;
        cv::Point2f bboxTL;
        cv::Point2f bboxBR;
        cv::Point2i bias;
    };

    struct PreprocessResult {
        cv::Mat blob;
        cv::Point2f rotatedBboxTL;
        cv::Point2f rotatedBboxBR;
        double angleDeg = 0.0;
        cv::Mat rotationMatrix;
        cv::Point2i padBias;
    };

    CropResult cropAndPadFromPalm(const cv::Mat& image, cv::Point2f bboxTL, cv::Point2f bboxBR,
                                   bool forRotation) const;
    PreprocessResult preprocess(const cv::Mat& image, const std::array<float, 18>& palm) const;
    std::optional<HandPoseResult> postprocess(const std::vector<cv::Mat>& outputs,
                                               const PreprocessResult& pre) const;

    std::string model_path_;
    float conf_threshold_;
    int backend_id_;
    int target_id_;
    cv::Size input_size_;
    cv::dnn::Net model_;

    // Landmark indices within the 7-point palm keypoint set.
    static constexpr int kPalmBaseIdx = 0;
    static constexpr int kMiddleFingerBaseIdx = 2;

    // Crop/rotate box shaping constants (mirrors mp_handpose.py exactly).
    static const cv::Point2f kPreShiftVec;
    static constexpr float kPreEnlargeFactor = 4.f;
    static const cv::Point2f kPalmShiftVec;
    static constexpr float kPalmEnlargeFactor = 3.f;
    static const cv::Point2f kHandShiftVec;
    static constexpr float kHandEnlargeFactor = 1.65f;
};
