#ifndef HAND_TRACKER_H
#define HAND_TRACKER_H

#include <array>
#include <memory>
#include <string>

#include <opencv2/opencv.hpp>

#include "MPHandPose.h"
#include "MPPalmDet.h"

// Finds the index fingertip using the OpenCV Zoo MediaPipe hands pipeline
// (MPPalmDet -> MPHandPose) instead of a YCrCb skin-color heuristic.
//
// The public surface intentionally mirrors the old color-based HandTracker
// (detectHand/isDetected/getFingerTip/drawDebug) so main.cpp needed only
// small changes -- the skin-color trackbar tuning members and
// createTuningWindow() are gone since there's nothing to calibrate with a
// trained model.
//
// IMPORTANT: isDetected() reports true only when the hand is making a
// POINTING gesture (index finger extended, other three curled) -- this
// matches the app's stated interaction ("point your index finger up to
// write, fold it to lift the pen"), the same intent the old convex-hull
// heuristic was aiming for. A visible hand that is NOT pointing (e.g. an
// open palm) reports isDetected() == false, so it lifts the pen, same as a
// hand not being visible at all. main.cpp's existing addPoint/endStroke
// logic therefore works completely unchanged.
class HandTracker {
public:
    // Model paths default to the same filenames the standalone finger_tracer
    // demo expects alongside the executable. Ship both .onnx files next to
    // the built binary (see CMakeLists.txt).
    explicit HandTracker(const std::string& palmModelPath = "palm_detection_mediapipe_2023feb.onnx",
                          const std::string& handModelPath = "handpose_estimation_mediapipe_2023feb.onnx",
                          float palmConfThreshold = 0.5f, float handConfThreshold = 0.8f);
    ~HandTracker();

    // False if either ONNX model failed to load -- check this once after
    // construction; detectHand() silently no-ops every frame otherwise.
    bool isReady() const;

    // Process a video frame to detect the hand and fingertip.
    void detectHand(const cv::Mat& frame);

    // Pixel position of the index fingertip (landmark 8), valid only when
    // isDetected() is true. (-1, -1) otherwise, matching the old API.
    cv::Point getFingerTip() const;
    bool isDetected() const;

    // Draws the 21-point hand skeleton and fingertip marker, for debugging.
    void drawDebug(cv::Mat& frame) const;

    // Once a hand is locked on, the (expensive) full-frame palm detector is
    // skipped for up to this many frames and the previous frame's hand pose
    // is reused as the region of interest instead (this is how MediaPipe's
    // own pipeline works). Lower = more robust to fast motion / hands
    // re-entering frame, higher = faster. Default 5.
    void setRedetectInterval(int frames);

private:
    std::unique_ptr<MPPalmDet> m_palmDet;
    std::unique_ptr<MPHandPose> m_handPose;
    bool m_ready;

    bool m_detected;
    cv::Point m_fingerTip;

    std::array<cv::Point3f, 21> m_lastLandmarks{};
    bool m_haveLandmarks;

    // Palm-detection tracking state (see setRedetectInterval).
    bool m_haveTrackedPalm;
    std::array<float, 18> m_trackedPalmInput{};
    int m_framesSinceDetect;
    int m_redetectInterval;

    static std::array<float, 18> palmInputFromPose(const HandPoseResult& pose);
};

#endif // HAND_TRACKER_H
