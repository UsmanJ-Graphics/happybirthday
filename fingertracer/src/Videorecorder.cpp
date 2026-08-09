#include "VideoRecorder.h"
#include <iostream>
#include <sstream>
#include <cstdlib>

VideoRecorder::VideoRecorder() : m_recording(false) {
}

VideoRecorder::~VideoRecorder() {
    finalize();
}

bool VideoRecorder::begin(const std::string& outputPath, double fps, cv::Size frameSize) {
    // Different OpenCV-on-Windows builds ship with different working video
    // I/O backends: FFMPEG needs its DLL sitting next to the .exe, MSMF
    // doesn't support every fourcc. Try a few (backend, fourcc, container)
    // combinations in order of preference, and fall all the way back to
    // Motion-JPEG in an .avi container -- OpenCV can always write that one
    // without any external codec/DLL at all.
    std::string base = outputPath;
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);

    struct Attempt { int api; int fourcc; const char* ext; const char* label; };
    const Attempt attempts[] = {
        { cv::CAP_FFMPEG, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), ".mp4", "FFMPEG/mp4v" },
        { cv::CAP_FFMPEG, cv::VideoWriter::fourcc('a', 'v', 'c', '1'), ".mp4", "FFMPEG/avc1" },
        { cv::CAP_MSMF,   cv::VideoWriter::fourcc('H', '2', '6', '4'), ".mp4", "MSMF/H264" },
        { cv::CAP_ANY,    cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), ".avi", "default/MJPG (fallback)" },
    };

    for (const auto& a : attempts) {
        std::string path = base + a.ext;
        if (m_writer.open(path, a.api, a.fourcc, fps, frameSize, true)) {
            std::cout << "Video export using " << a.label << " -> " << path << std::endl;
            m_outputPath = path;
            m_recording = true;
            return true;
        }
        m_writer.release();
    }

    std::cerr << "Error: Could not open a video writer for " << outputPath
        << " (tried FFMPEG, MSMF, and a Motion-JPEG fallback -- all failed)." << std::endl;
    std::cerr << "This means OpenCV's video I/O was built without any usable encoder backend, "
        "or opencv_videoio_ffmpeg<version>_64.dll is missing next to the .exe. "
        "Check the 'Video I/O' section printed at program startup." << std::endl;
    return false;
}

void VideoRecorder::addFrame(const cv::Mat& frame) {
    if (m_recording && !frame.empty()) {
        m_writer.write(frame);
    }
}

void VideoRecorder::finalize() {
    if (m_recording) {
        m_writer.release();
        m_recording = false;
    }
}

bool VideoRecorder::isRecording() const {
    return m_recording;
}

std::string VideoRecorder::getOutputPath() const {
    return m_outputPath;
}

bool VideoRecorder::ffmpegAvailable() {
    // "ffmpeg -version" returns 0 if found and runnable; redirect output so
    // it doesn't spam the console.
    int result = std::system("ffmpeg -version >nul 2>nul");
    return result == 0;
}

bool VideoRecorder::muxAudio(const std::string& videoPath, const std::string& audioPath,
    long startMs, long endMs, const std::string& finalOutputPath) {
    if (!ffmpegAvailable()) {
        std::cerr << "\nffmpeg was not found on PATH, so audio could not be added automatically." << std::endl;
        std::cerr << "Your silent video was still saved to: " << videoPath << std::endl;
        std::cerr << "To add audio yourself once ffmpeg is installed, run:\n"
            << "  ffmpeg -i \"" << videoPath << "\" -ss " << (startMs / 1000.0)
            << " -to " << (endMs / 1000.0) << " -i \"" << audioPath
            << "\" -map 0:v -map 1:a -c:v copy -c:a aac -shortest \""
            << finalOutputPath << "\"" << std::endl;
        return false;
    }

    std::stringstream cmd;
    cmd << "ffmpeg -y -i \"" << videoPath << "\""
        << " -ss " << (startMs / 1000.0) << " -to " << (endMs / 1000.0)
        << " -i \"" << audioPath << "\""
        << " -map 0:v -map 1:a -c:v copy -c:a aac -shortest \""
        << finalOutputPath << "\"";

    std::cout << "Muxing audio with ffmpeg..." << std::endl;
    int result = std::system(cmd.str().c_str());

    if (result != 0) {
        std::cerr << "ffmpeg reported an error muxing audio. Silent video kept at: " << videoPath << std::endl;
        return false;
    }

    std::cout << "Final video with audio saved to: " << finalOutputPath << std::endl;
    return true;
}