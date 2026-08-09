#include "BackgroundSource.h"
#include <iostream>
#include <sstream>
#include <fstream>
#include <opencv2/core/utils/logger.hpp>

BackgroundSource::BackgroundSource()
    : m_type(BackgroundType::NONE), m_playbackIndex(0) {
}

bool BackgroundSource::loadImage(const std::string& filepath) {
    cv::Mat img = cv::imread(filepath);
    if (img.empty()) {
        std::cerr << "Error: Could not load background image from " << filepath << std::endl;
        return false;
    }
    m_image = img;
    m_type = BackgroundType::IMAGE;
    m_videoFrames.clear();
    m_playbackIndex = 0;
    return true;
}

bool BackgroundSource::loadVideoWithTrim(const std::string& filepath, cv::Size targetSize, int maxFrames) {
    {
        std::ifstream probe(filepath, std::ios::binary | std::ios::ate);
        if (!probe.is_open()) {
            std::cerr << "Error: '" << filepath << "' does not exist or can't be opened "
                "(check the path/typo before anything OpenCV-related)." << std::endl;
            return false;
        }
        std::streamoff size = probe.tellg();
        std::cout << "File found, size = " << size << " bytes." << std::endl;
        if (size <= 0) {
            std::cerr << "Error: file exists but is empty (0 bytes)." << std::endl;
            return false;
        }
    }

    // A plain cv::VideoCapture cap(filepath) lets OpenCV pick a backend for
    // you, and on Windows that pick can silently fail on files that would
    // open fine with a different backend. Try the common ones explicitly so
    // we (a) succeed more often and (b) can tell the user what actually went
    // wrong instead of one flat "could not open" message.
    struct BackendOption { int api; const char* name; };
    const BackendOption backends[] = {
        { cv::CAP_FFMPEG, "FFMPEG" },
        { cv::CAP_MSMF,   "MSMF" },
        { cv::CAP_ANY,    "default" }
    };

    cv::VideoCapture cap;
    bool opened = false;

    // Bump OpenCV's own logging up for just this call so whichever backend
    // rejects the file prints its actual reason (missing plugin DLL, codec
    // not found, container parse error, etc.) instead of us having to guess.
    auto prevLogLevel = cv::utils::logging::getLogLevel();
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_DEBUG);

    for (const auto& b : backends) {
        std::cout << "--- trying " << b.name << " backend ---" << std::endl;
        cap.open(filepath, b.api);
        if (cap.isOpened()) {
            std::cout << "Opened video using the " << b.name << " backend." << std::endl;
            opened = true;
            break;
        }
        cap.release();
    }

    cv::utils::logging::setLogLevel(prevLogLevel);

    if (!opened) {
        std::cerr << "Error: Could not open background video " << filepath << std::endl;
        std::cerr << "This is almost always one of:" << std::endl;
        std::cerr << "  1) opencv_videoio_ffmpeg<version>_64.dll is missing next to the .exe" << std::endl;
        std::cerr << "     (copy it from OpenCV's bin folder, same as the .onnx model files)." << std::endl;
        std::cerr << "  2) The file's codec (e.g. HEVC/H.265) isn't supported by any available backend." << std::endl;
        std::cerr << "  3) The path is wrong, or the file is corrupted - try playing it in VLC/Media Player first." << std::endl;
        return false;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 1.0 || fps > 240.0) fps = 30.0; // guard against bogus metadata

    std::vector<cv::Mat> allFrames;
    cv::Mat frame;
    while (cap.read(frame) && static_cast<int>(allFrames.size()) < maxFrames) {
        cv::Mat resized;
        cv::resize(frame, resized, targetSize);
        allFrames.push_back(resized);
    }
    cap.release();

    if (allFrames.empty()) {
        std::cerr << "Error: Background video contained no readable frames." << std::endl;
        return false;
    }

    if (static_cast<int>(allFrames.size()) >= maxFrames) {
        std::cout << "Note: video longer than the " << maxFrames
            << "-frame preview cap; only the first portion was loaded." << std::endl;
    }

    std::vector<cv::Mat> trimmed = runTrimUI(allFrames, fps);
    if (trimmed.empty()) {
        // User cancelled entirely - fall back to no background
        return false;
    }

    m_videoFrames = trimmed;
    m_type = BackgroundType::VIDEO;
    m_playbackIndex = 0;
    return true;
}

std::vector<cv::Mat> BackgroundSource::runTrimUI(const std::vector<cv::Mat>& frames, double sourceFps) {
    const std::string winName = "Trim Background Video";
    cv::namedWindow(winName, cv::WINDOW_AUTOSIZE);

    int cur = 0;
    int total = static_cast<int>(frames.size());
    int inPoint = 0;
    int outPoint = total - 1;

    while (true) {
        cv::Mat display = frames[cur].clone();

        // HUD bar
        cv::Mat overlay = display.clone();
        cv::rectangle(overlay, cv::Point(0, 0), cv::Point(display.cols, 60), cv::Scalar(20, 20, 20), -1);
        cv::addWeighted(overlay, 0.65, display, 0.35, 0, display);

        double curSec = cur / sourceFps;
        double totalSec = total / sourceFps;
        std::stringstream line1, line2;
        line1 << "Frame " << (cur + 1) << "/" << total << "  (" << curSec << "s / " << totalSec << "s)";
        line2 << "IN=" << inPoint << "  OUT=" << outPoint
            << "   [Left/Right: step]  [ [ / ] : jump 10]  [I: set in]  [O: set out]  [Enter: confirm]  [ESC: use full clip]";
        cv::putText(display, line1.str(), cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        cv::putText(display, line2.str(), cv::Point(10, 45), cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(200, 255, 200), 1, cv::LINE_AA);

        // Progress bar with in/out markers
        int barY = display.rows - 20;
        cv::line(display, cv::Point(10, barY), cv::Point(display.cols - 10, barY), cv::Scalar(90, 90, 90), 3);
        auto frameToX = [&](int f) {
            return 10 + static_cast<int>((display.cols - 20) * (static_cast<double>(f) / std::max(1, total - 1)));
            };
        cv::line(display, cv::Point(frameToX(inPoint), barY - 8), cv::Point(frameToX(inPoint), barY + 8), cv::Scalar(0, 255, 0), 2);
        cv::line(display, cv::Point(frameToX(outPoint), barY - 8), cv::Point(frameToX(outPoint), barY + 8), cv::Scalar(0, 0, 255), 2);
        cv::circle(display, cv::Point(frameToX(cur), barY), 5, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);

        cv::imshow(winName, display);
        int key = cv::waitKey(0);

        if (key == 27) { // ESC - use full clip untrimmed
            cv::destroyWindow(winName);
            return frames;
        }
        else if (key == 13) { // Enter - confirm trim
            cv::destroyWindow(winName);
            if (inPoint >= outPoint) {
                std::cout << "Invalid trim range, using full clip instead." << std::endl;
                return frames;
            }
            return std::vector<cv::Mat>(frames.begin() + inPoint, frames.begin() + outPoint + 1);
        }
        else if (key == 2555904 || key == 'd' || key == 'D') { // Right arrow
            cur = std::min(total - 1, cur + 1);
        }
        else if (key == 2424832 || key == 'a' || key == 'A') { // Left arrow
            cur = std::max(0, cur - 1);
        }
        else if (key == ']') {
            cur = std::min(total - 1, cur + 10);
        }
        else if (key == '[') {
            cur = std::max(0, cur - 10);
        }
        else if (key == 'i' || key == 'I') {
            inPoint = cur;
        }
        else if (key == 'o' || key == 'O') {
            outPoint = cur;
        }
    }
}

cv::Mat BackgroundSource::getFrame(cv::Size targetSize) {
    if (m_type == BackgroundType::IMAGE) {
        cv::Mat resized;
        cv::resize(m_image, resized, targetSize);
        return resized;
    }
    else if (m_type == BackgroundType::VIDEO && !m_videoFrames.empty()) {
        cv::Mat frame = m_videoFrames[m_playbackIndex];
        m_playbackIndex = (m_playbackIndex + 1) % m_videoFrames.size(); // loop
        if (frame.size() != targetSize) {
            cv::Mat resized;
            cv::resize(frame, resized, targetSize);
            return resized;
        }
        return frame;
    }
    return cv::Mat();
}

cv::Mat BackgroundSource::peekFrame(cv::Size targetSize) const {
    if (m_type == BackgroundType::IMAGE) {
        cv::Mat resized;
        cv::resize(m_image, resized, targetSize);
        return resized;
    }
    else if (m_type == BackgroundType::VIDEO && !m_videoFrames.empty()) {
        cv::Mat frame = m_videoFrames[m_playbackIndex];
        if (frame.size() != targetSize) {
            cv::Mat resized;
            cv::resize(frame, resized, targetSize);
            return resized;
        }
        return frame;
    }
    return cv::Mat();
}

void BackgroundSource::reset() {
    m_playbackIndex = 0;
}

bool BackgroundSource::hasBackground() const {
    return m_type != BackgroundType::NONE;
}

BackgroundType BackgroundSource::getType() const {
    return m_type;
}