// finger_tracer.cpp
//
// "Finger tracer" / air-drawing demo built on the OpenCV Zoo MediaPipe hands
// pipeline (MPPalmDet -> MPHandPose). Point your index finger at the camera
// to draw; other hand shapes change mode. See the on-screen HUD or --help.
//
// Pipeline per frame:
//   1. MPPalmDet finds palm bounding boxes + 7 keypoints in the raw frame.
//   2. The highest-scoring palm is fed to MPHandPose, which returns 21 3D
//      hand landmarks in image coordinates.
//   3. A simple "which fingers are extended" heuristic (tip-to-wrist distance
//      vs pip-to-wrist distance) turns the landmark set into a draw/move/
//      clear gesture, and the index fingertip (landmark 8) is smoothed and
//      appended to a persistent trail layer that's alpha-blended over video.
//
// Gestures:
//   - Point (index out, other fingers curled)  -> draw
//   - Open palm (all fingers out)               -> move cursor, pen up
//   - Fist (all fingers curled) held ~0.7s       -> clear the canvas
//
// Controls:
//   c        clear canvas
//   s        save a snapshot (frame + drawing) to PNG
//   1-6      change ink color
//   [ / ]    decrease / increase brush thickness
//   q / ESC  quit

#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <iostream>
#include <vector>

#include <opencv2/opencv.hpp>

#include "MPHandPose.h"
#include "MPPalmDet.h"

namespace {

    const std::vector<cv::Scalar> kPalette = {
        {60, 60, 255},    // red      (BGR)
        {60, 200, 255},   // orange
        {60, 255, 60},    // green
        {255, 200, 60},   // cyan-ish blue
        {255, 60, 200},   // purple
        {255, 255, 255},  // white
    };

    float dist2f(const cv::Point2f& a, const cv::Point2f& b) { return static_cast<float>(cv::norm(a - b)); }

    bool fingerExtended(const std::array<cv::Point3f, 21>& lm, int pip, int tip) {
        cv::Point2f wrist(lm[0].x, lm[0].y);
        cv::Point2f pipPt(lm[pip].x, lm[pip].y);
        cv::Point2f tipPt(lm[tip].x, lm[tip].y);
        return dist2f(tipPt, wrist) > dist2f(pipPt, wrist) * 1.15f;
    }

    enum class Gesture { kDraw, kMove, kFist, kNone };

    Gesture classifyGesture(const std::array<cv::Point3f, 21>& lm) {
        bool index = fingerExtended(lm, 6, 8);
        bool middle = fingerExtended(lm, 10, 12);
        bool ring = fingerExtended(lm, 14, 16);
        bool pinky = fingerExtended(lm, 18, 20);

        if (index && !middle && !ring && !pinky) return Gesture::kDraw;
        if (index && middle && ring && pinky) return Gesture::kMove;
        if (!index && !middle && !ring && !pinky) return Gesture::kFist;
        return Gesture::kNone;
    }

    // Build an 18-float "palm detection" input (see PalmDetection::toHandPoseInput) out of the
    // PREVIOUS frame's hand pose result, so MPHandPose can be re-run directly on the new frame
    // without going through the (much more expensive) full-frame MPPalmDet search again. This is
    // how MediaPipe's own pipeline works: the palm detector only runs on the first frame / after
    // tracking loss, and subsequent frames reuse the hand model's own region-of-interest output.
    //
    // Landmark index layout used here matches MPHandPose.h's comment block:
    //   0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky (each *_MCP is the
    //   first index in its group).
    std::array<float, 18> palmInputFromPrevPose(const HandPoseResult& pose) {
        std::array<float, 18> out{};
        out[0] = pose.bboxTopLeft.x;
        out[1] = pose.bboxTopLeft.y;
        out[2] = pose.bboxBottomRight.x;
        out[3] = pose.bboxBottomRight.y;

        static const int kPalmLandmarkSourceIdx[7] = {
            0,   // wrist
            5,   // index MCP
            9,   // middle MCP
            13,  // ring MCP
            17,  // pinky MCP
            1,   // thumb CMC
            2,   // thumb MCP
        };
        for (int i = 0; i < 7; ++i) {
            const cv::Point3f& p = pose.landmarks[kPalmLandmarkSourceIdx[i]];
            out[4 + i * 2] = p.x;
            out[4 + i * 2 + 1] = p.y;
        }
        return out;
    }

    void drawHud(cv::Mat& frame, const std::string& modeText, const cv::Scalar& inkColor, int thickness) {
        cv::rectangle(frame, cv::Point(0, 0), cv::Point(frame.cols, 34), cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(frame, modeText, cv::Point(8, 23), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1,
            cv::LINE_AA);
        cv::circle(frame, cv::Point(frame.cols - 24, 17), thickness + 3, inkColor, cv::FILLED);
        std::string hint = "c:clear s:save 1-6:color []:size q:quit";
        int baseline = 0;
        cv::Size ts = cv::getTextSize(hint, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
        cv::putText(frame, hint, cv::Point(frame.cols - 48 - ts.width, 23), cv::FONT_HERSHEY_SIMPLEX, 0.45,
            cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
    }

}  // namespace

int main(int argc, char** argv) {
    cv::CommandLineParser parser(
        argc, argv,
        "{help h usage ? |      | show this help message}"
        "{palm_model     | palm_detection_mediapipe_2023feb.onnx | path to palm detector ONNX}"
        "{hand_model     | handpose_estimation_mediapipe_2023feb.onnx | path to hand pose ONNX}"
        "{input i        |      | video/image file to use instead of the webcam}"
        "{output o       |      | write annotated output to this video/image file instead of showing a window}"
        "{camera cam     | 0    | webcam device index}"
        "{palm_conf      | 0.5  | palm detector score threshold}"
        "{hand_conf      | 0.8  | hand pose confidence threshold}"
        "{width          | 640  | requested webcam capture width}"
        "{height         | 480  | requested webcam capture height}"
        "{backend        | 0    | DNN backend id (cv::dnn::Backend enum: 0=default/OpenCV, "
        "2=OpenVINO/Inference Engine, 5=CUDA)}"
        "{target         | 0    | DNN target id (cv::dnn::Target enum: 0=CPU, 1=OpenCL, 6=CUDA)}"
        "{threads        | 0    | cv::setNumThreads() override; 0 = let OpenCV pick (usually all cores)}"
        "{redetect       | 5    | run the (slow) palm detector once every N frames while a hand is tracked; "
        "1 = every frame, matching the old behavior}"
        "{smoothing      | 0.5  | fingertip smoothing alpha (0-1). Higher = snappier/less lag, "
        "lower = smoother but more visible drag behind your real fingertip}");

    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    int threadOverride = parser.get<int>("threads");
    if (threadOverride > 0) {
        cv::setNumThreads(threadOverride);
    }
    std::cout << "OpenCV using " << cv::getNumThreads() << " threads (of " << cv::getNumberOfCPUs()
        << " logical CPUs detected)" << std::endl;

    std::string palmModelPath = parser.get<std::string>("palm_model");
    std::string handModelPath = parser.get<std::string>("hand_model");
    std::string inputPath = parser.get<std::string>("input");
    std::string outputPath = parser.get<std::string>("output");
    int cameraIdx = parser.get<int>("camera");
    float palmConf = parser.get<float>("palm_conf");
    float handConf = parser.get<float>("hand_conf");
    int capWidth = parser.get<int>("width");
    int capHeight = parser.get<int>("height");
    int backendId = parser.get<int>("backend");
    int targetId = parser.get<int>("target");
    int redetectInterval = std::max(1, parser.get<int>("redetect"));

    MPPalmDet palmDet(palmModelPath, /*nmsThreshold=*/0.3f, /*scoreThreshold=*/palmConf, /*topK=*/5000,
        backendId, targetId);
    MPHandPose handPose(handModelPath, /*confThreshold=*/handConf, backendId, targetId);

    cv::VideoCapture cap;
    bool isImageInput = false;
    cv::Mat staticImage;
    if (!inputPath.empty()) {
        staticImage = cv::imread(inputPath);
        if (!staticImage.empty()) {
            isImageInput = true;
        }
        else {
            cap.open(inputPath);
            if (!cap.isOpened()) {
                std::cerr << "Could not open input: " << inputPath << std::endl;
                return 1;
            }
        }
    }
    else {
        cap.open(cameraIdx);
        if (!cap.isOpened()) {
            std::cerr << "Could not open camera index " << cameraIdx << std::endl;
            return 1;
        }
        // Ask for a modest capture size. The models only ever see 192x192 / 224x224
        // crops, so capturing at e.g. 1080p just burns time resizing/warping a much
        // bigger cv::Mat every frame for no accuracy benefit. Not all cameras honor
        // this exactly, but most UVC webcams do.
        cap.set(cv::CAP_PROP_FRAME_WIDTH, capWidth);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, capHeight);
        // Many UVC webcams default to an uncompressed format (YUYV) that can saturate
        // USB bandwidth at 640x480/30fps and stall cap >> frame. Requesting MJPG usually
        // fixes that; harmless no-op if the camera/backend ignores it.
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    }

    cv::Mat canvas;             // persistent ink layer, same size as frame, black = empty
    cv::Mat canvasMask;         // CV_8UC1, 255 wherever canvas has ink, maintained incrementally
    // (avoids a full-frame cvtColor+threshold every single frame)
    cv::Point2f smoothedTip(-1.f, -1.f);
    bool haveSmoothedTip = false;
    cv::Point2f lastDrawPoint(-1.f, -1.f);
    bool havePrevDrawPoint = false;

    int colorIdx = 0;
    int thickness = 6;
    float smoothingAlpha = parser.get<float>("smoothing");  // higher = more responsive, lower = smoother

    std::chrono::steady_clock::time_point fistStart{};
    bool fistTiming = false;
    const double kFistHoldSecondsToClear = 0.7;

    cv::VideoWriter writer;
    bool writingVideo = false;

    // Palm-detection tracking state: once a hand is found, skip the expensive full-frame
    // palm search for a few frames and reuse the previous hand pose as the region of
    // interest instead; periodically re-run full palm detection to recover from drift or
    // pick up a hand re-entering frame.
    bool haveTrackedPalm = false;
    std::array<float, 18> trackedPalmInput{};
    int framesSinceDetect = 0;

    // Timing diagnostics: accumulate per-stage milliseconds and dump an average
    // breakdown to stderr every kTimingReportFrames frames, so it's obvious whether
    // the bottleneck is camera capture, palm detection, hand pose, or rendering.
    double sumCaptureMs = 0, sumPalmMs = 0, sumHandMs = 0, sumRenderMs = 0, sumTotalMs = 0;
    int timingFrameCount = 0;
    const int kTimingReportFrames = 30;
    double liveFps = 0.0;

    while (true) {
        int64 tFrameStart = cv::getTickCount();
        cv::Mat frame;
        if (isImageInput) {
            frame = staticImage.clone();
        }
        else {
            cap >> frame;
            if (frame.empty()) break;
        }
        int64 tAfterCapture = cv::getTickCount();

        if (canvas.empty()) {
            canvas = cv::Mat::zeros(frame.size(), CV_8UC3);
            canvasMask = cv::Mat::zeros(frame.size(), CV_8UC1);
        }

        // Only run the (expensive) full-frame palm detector when we don't already have a
        // tracked hand, or every `redetectInterval` frames as a periodic sanity check.
        bool runPalmDetect = !haveTrackedPalm || framesSinceDetect >= redetectInterval;

        std::array<float, 18> palmInput{};
        bool havePalmInput = false;

        if (runPalmDetect) {
            std::vector<PalmDetection> palms = palmDet.infer(frame);
            framesSinceDetect = 0;
            if (!palms.empty()) {
                const PalmDetection* best = &palms[0];
                for (const auto& p : palms) {
                    if (p.score > best->score) best = &p;
                }
                palmInput = best->toHandPoseInput();
                havePalmInput = true;
            }
        }
        else if (haveTrackedPalm) {
            palmInput = trackedPalmInput;
            havePalmInput = true;
        }
        int64 tAfterPalm = cv::getTickCount();

        Gesture gesture = Gesture::kNone;
        cv::Point2f tip(-1.f, -1.f);
        bool haveHand = false;

        if (havePalmInput) {
            auto poseOpt = handPose.infer(frame, palmInput);
            if (poseOpt) {
                haveHand = true;
                const HandPoseResult& pose = *poseOpt;
                gesture = classifyGesture(pose.landmarks);
                tip = cv::Point2f(pose.landmarks[8].x, pose.landmarks[8].y);

                // Reuse this frame's hand as next frame's region of interest.
                trackedPalmInput = palmInputFromPrevPose(pose);
                haveTrackedPalm = true;
                framesSinceDetect++;

                // Draw a light skeleton overlay so it's clear what's being tracked.
                static const int kBones[][2] = { {0, 1},  {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},
                                                 {6, 7},  {7, 8},   {0, 9},   {9, 10},  {10, 11}, {11, 12},
                                                 {0, 13}, {13, 14}, {14, 15}, {15, 16}, {0, 17},  {17, 18},
                                                 {18, 19}, {19, 20}, {5, 9},  {9, 13},  {13, 17} };
                for (auto& b : kBones) {
                    cv::Point p1(static_cast<int>(pose.landmarks[b[0]].x), static_cast<int>(pose.landmarks[b[0]].y));
                    cv::Point p2(static_cast<int>(pose.landmarks[b[1]].x), static_cast<int>(pose.landmarks[b[1]].y));
                    cv::line(frame, p1, p2, cv::Scalar(0, 180, 0), 1, cv::LINE_AA);
                }
                cv::circle(frame, cv::Point(static_cast<int>(tip.x), static_cast<int>(tip.y)), 5,
                    cv::Scalar(0, 255, 255), cv::FILLED, cv::LINE_AA);
            }
            else {
                // Hand pose lost confidence on the tracked ROI -> force a full re-detect
                // next frame instead of drifting on stale/garbage coordinates.
                haveTrackedPalm = false;
            }
        }
        else {
            haveTrackedPalm = false;
        }
        int64 tAfterHandPose = cv::getTickCount();

        // --- gesture state machine ---
        std::string modeText = "no hand";
        if (haveHand) {
            if (gesture == Gesture::kFist) {
                modeText = "fist (hold to clear)";
                if (!fistTiming) {
                    fistTiming = true;
                    fistStart = std::chrono::steady_clock::now();
                }
                else {
                    double held = std::chrono::duration<double>(std::chrono::steady_clock::now() - fistStart).count();
                    if (held >= kFistHoldSecondsToClear) {
                        canvas.setTo(cv::Scalar(0, 0, 0));
                        canvasMask.setTo(cv::Scalar(0));
                        fistTiming = false;
                    }
                }
                haveSmoothedTip = false;
                havePrevDrawPoint = false;
            }
            else {
                fistTiming = false;
                if (!haveSmoothedTip) {
                    smoothedTip = tip;
                    haveSmoothedTip = true;
                }
                else {
                    smoothedTip = smoothingAlpha * tip + (1.f - smoothingAlpha) * smoothedTip;
                }

                if (gesture == Gesture::kDraw) {
                    modeText = "drawing";
                    if (havePrevDrawPoint) {
                        cv::line(canvas, lastDrawPoint, smoothedTip, kPalette[colorIdx], thickness, cv::LINE_AA);
                        cv::line(canvasMask, lastDrawPoint, smoothedTip, cv::Scalar(255), thickness, cv::LINE_AA);
                    }
                    cv::circle(canvas, smoothedTip, thickness / 2, kPalette[colorIdx], cv::FILLED, cv::LINE_AA);
                    cv::circle(canvasMask, smoothedTip, thickness / 2, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
                    lastDrawPoint = smoothedTip;
                    havePrevDrawPoint = true;
                }
                else {
                    modeText = (gesture == Gesture::kMove) ? "pen up (open palm)" : "pen up";
                    havePrevDrawPoint = false;
                }
            }
        }
        else {
            fistTiming = false;
            haveSmoothedTip = false;
            havePrevDrawPoint = false;
        }

        // Composite ink layer over the frame. canvasMask is maintained incrementally
        // above (only where we actually drew), so this is a single masked copy instead
        // of a full-frame cvtColor + threshold + two bitwise_and calls every frame.
        cv::Mat composited = frame.clone();
        canvas.copyTo(composited, canvasMask);

        if (liveFps > 0.0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), " | %.1f fps", liveFps);
            modeText += buf;
        }

        if (!outputPath.empty()) {
            // File output isn't mirrored, so HUD text is drawn as-is.
            drawHud(composited, modeText, kPalette[colorIdx], thickness);
            if (isImageInput) {
                cv::imwrite(outputPath, composited);
                std::cout << "Wrote " << outputPath << std::endl;
                break;
            }
            if (!writingVideo) {
                int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
                double fps = cap.isOpened() ? cap.get(cv::CAP_PROP_FPS) : 30.0;
                if (fps <= 1.0) fps = 30.0;
                writer.open(outputPath, fourcc, fps, composited.size());
                writingVideo = writer.isOpened();
                if (!writingVideo) {
                    std::cerr << "Could not open output writer for " << outputPath << std::endl;
                    return 1;
                }
            }
            writer.write(composited);
        }
        else {
            // Mirror the webcam feed FIRST, then draw the HUD, so the text stays readable
            // instead of being mirrored along with the video.
            cv::flip(composited, composited, 1);
            drawHud(composited, modeText, kPalette[colorIdx], thickness);
            cv::imshow("Finger Tracer", composited);
            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 27) break;
            if (key == 'c') { canvas.setTo(cv::Scalar(0, 0, 0)); canvasMask.setTo(cv::Scalar(0)); }
            if (key == 's') {
                std::string fname = "finger_tracer_snapshot.png";
                cv::imwrite(fname, composited);
                std::cout << "Saved " << fname << std::endl;
            }
            if (key >= '1' && key <= '6') colorIdx = key - '1';
            if (key == '[') thickness = std::max(2, thickness - 2);
            if (key == ']') thickness = std::min(40, thickness + 2);
        }

        if (isImageInput && outputPath.empty()) {
            // Static image with a live window: just keep showing until the user quits.
            continue;
        }

        // --- timing report ---
        int64 tFrameEnd = cv::getTickCount();
        double freq = cv::getTickFrequency();
        sumCaptureMs += (tAfterCapture - tFrameStart) / freq * 1000.0;
        sumPalmMs += (tAfterPalm - tAfterCapture) / freq * 1000.0;
        sumHandMs += (tAfterHandPose - tAfterPalm) / freq * 1000.0;
        sumRenderMs += (tFrameEnd - tAfterHandPose) / freq * 1000.0;
        sumTotalMs += (tFrameEnd - tFrameStart) / freq * 1000.0;
        timingFrameCount++;
        if (timingFrameCount >= kTimingReportFrames) {
            liveFps = 1000.0 / (sumTotalMs / timingFrameCount);
            std::cerr << "[timing] avg over " << timingFrameCount << " frames (ms): capture="
                << (sumCaptureMs / timingFrameCount) << " palm_detect=" << (sumPalmMs / timingFrameCount)
                << " hand_pose=" << (sumHandMs / timingFrameCount) << " render=" << (sumRenderMs / timingFrameCount)
                << " total=" << (sumTotalMs / timingFrameCount) << "  (" << liveFps << " fps)" << std::endl;
            sumCaptureMs = sumPalmMs = sumHandMs = sumRenderMs = sumTotalMs = 0.0;
            timingFrameCount = 0;
        }
    }

    return 0;
}