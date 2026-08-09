#include "HandTracker.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

float dist2f(const cv::Point2f& a, const cv::Point2f& b) { return static_cast<float>(cv::norm(a - b)); }

bool fingerExtended(const std::array<cv::Point3f, 21>& lm, int pip, int tip) {
    cv::Point2f wrist(lm[0].x, lm[0].y);
    cv::Point2f pipPt(lm[pip].x, lm[pip].y);
    cv::Point2f tipPt(lm[tip].x, lm[tip].y);
    return dist2f(tipPt, wrist) > dist2f(pipPt, wrist) * 1.15f;
}

// index out, other three curled -> the "point to write" gesture.
bool isPointingGesture(const std::array<cv::Point3f, 21>& lm) {
    bool index = fingerExtended(lm, 6, 8);
    bool middle = fingerExtended(lm, 10, 12);
    bool ring = fingerExtended(lm, 14, 16);
    bool pinky = fingerExtended(lm, 18, 20);
    return index && !middle && !ring && !pinky;
}

}  // namespace

HandTracker::HandTracker(const std::string& palmModelPath, const std::string& handModelPath,
                          float palmConfThreshold, float handConfThreshold)
    : m_ready(false),
      m_detected(false),
      m_fingerTip(-1, -1),
      m_haveLandmarks(false),
      m_haveTrackedPalm(false),
      m_framesSinceDetect(0),
      m_redetectInterval(5) {
    try {
        m_palmDet = std::make_unique<MPPalmDet>(palmModelPath, /*nmsThreshold=*/0.3f, palmConfThreshold);
        m_handPose = std::make_unique<MPHandPose>(handModelPath, handConfThreshold);
        m_ready = true;
    } catch (const cv::Exception& e) {
        std::cerr << "HandTracker: failed to load model(s): " << e.what() << std::endl;
        m_ready = false;
    }
}

HandTracker::~HandTracker() = default;

bool HandTracker::isReady() const { return m_ready; }

void HandTracker::setRedetectInterval(int frames) { m_redetectInterval = std::max(1, frames); }

std::array<float, 18> HandTracker::palmInputFromPose(const HandPoseResult& pose) {
    std::array<float, 18> out{};
    out[0] = pose.bboxTopLeft.x;
    out[1] = pose.bboxTopLeft.y;
    out[2] = pose.bboxBottomRight.x;
    out[3] = pose.bboxBottomRight.y;

    // wrist, index/middle/ring/pinky MCP, thumb CMC, thumb MCP -- see
    // MPHandPose.h's landmark layout comment.
    static const int kPalmLandmarkSourceIdx[7] = {0, 5, 9, 13, 17, 1, 2};
    for (int i = 0; i < 7; ++i) {
        const cv::Point3f& p = pose.landmarks[kPalmLandmarkSourceIdx[i]];
        out[4 + i * 2] = p.x;
        out[4 + i * 2 + 1] = p.y;
    }
    return out;
}

void HandTracker::detectHand(const cv::Mat& frame) {
    m_detected = false;
    m_fingerTip = cv::Point(-1, -1);
    m_haveLandmarks = false;

    if (!m_ready || frame.empty()) return;

    // Only run the (expensive) full-frame palm detector when we don't
    // already have a tracked hand, or periodically as a sanity check.
    bool runPalmDetect = !m_haveTrackedPalm || m_framesSinceDetect >= m_redetectInterval;

    std::array<float, 18> palmInput{};
    bool havePalmInput = false;

    if (runPalmDetect) {
        std::vector<PalmDetection> palms = m_palmDet->infer(frame);
        m_framesSinceDetect = 0;
        if (!palms.empty()) {
            const PalmDetection* best = &palms[0];
            for (const auto& p : palms) {
                if (p.score > best->score) best = &p;
            }
            palmInput = best->toHandPoseInput();
            havePalmInput = true;
        }
    } else {
        palmInput = m_trackedPalmInput;
        havePalmInput = true;
    }

    if (!havePalmInput) {
        m_haveTrackedPalm = false;
        return;
    }

    auto poseOpt = m_handPose->infer(frame, palmInput);
    if (!poseOpt) {
        // Hand pose lost confidence on the tracked ROI -> force a full
        // re-detect next frame instead of drifting on stale coordinates.
        m_haveTrackedPalm = false;
        return;
    }

    const HandPoseResult& pose = *poseOpt;
    m_trackedPalmInput = palmInputFromPose(pose);
    m_haveTrackedPalm = true;
    m_framesSinceDetect++;

    m_lastLandmarks = pose.landmarks;
    m_haveLandmarks = true;

    if (isPointingGesture(pose.landmarks)) {
        m_detected = true;
        m_fingerTip = cv::Point(static_cast<int>(pose.landmarks[8].x), static_cast<int>(pose.landmarks[8].y));
    }
}

cv::Point HandTracker::getFingerTip() const { return m_fingerTip; }

bool HandTracker::isDetected() const { return m_detected; }

void HandTracker::drawDebug(cv::Mat& frame) const {
    if (frame.empty() || !m_haveLandmarks) return;

    static const int kBones[][2] = {{0, 1},  {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},
                                     {6, 7},  {7, 8},   {0, 9},   {9, 10},  {10, 11}, {11, 12},
                                     {0, 13}, {13, 14}, {14, 15}, {15, 16}, {0, 17},  {17, 18},
                                     {18, 19}, {19, 20}, {5, 9},  {9, 13},  {13, 17}};
    for (auto& b : kBones) {
        cv::Point p1(static_cast<int>(m_lastLandmarks[b[0]].x), static_cast<int>(m_lastLandmarks[b[0]].y));
        cv::Point p2(static_cast<int>(m_lastLandmarks[b[1]].x), static_cast<int>(m_lastLandmarks[b[1]].y));
        cv::line(frame, p1, p2, cv::Scalar(0, 180, 0), 1, cv::LINE_AA);
    }

    if (m_detected) {
        cv::circle(frame, m_fingerTip, 8, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
        cv::putText(frame, "Fingertip", m_fingerTip + cv::Point(10, -10), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
    }
}
