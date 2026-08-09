#ifndef VIDEO_RECORDER_H
#define VIDEO_RECORDER_H

#include <opencv2/opencv.hpp>
#include <string>

// Records composed frames to a silent video file, then (optionally) muxes in
// a trimmed audio segment using the external ffmpeg executable.
//
// LIMITATION: OpenCV's cv::VideoWriter cannot write audio streams at all -
// there is no pure-OpenCV way around this. Muxing audio therefore requires
// ffmpeg.exe to be available on PATH (or next to this program). If ffmpeg
// isn't found, the silent video is kept and the caller is told exactly how
// to mux it manually instead of silently producing a broken/no-op result.
class VideoRecorder {
public:
    VideoRecorder();
    ~VideoRecorder();

    bool begin(const std::string& outputPath, double fps, cv::Size frameSize);
    void addFrame(const cv::Mat& frame);
    void finalize();

    bool isRecording() const;
    std::string getOutputPath() const;

    // Returns true if ffmpeg appears to be available on this system.
    static bool ffmpegAvailable();

    // Muxes audioPath (trimmed to [startMs, endMs]) onto videoPath, writing
    // finalOutputPath. Returns true on success. If ffmpeg is unavailable or
    // the mux fails, videoPath is left untouched.
    static bool muxAudio(const std::string& videoPath, const std::string& audioPath,
                          long startMs, long endMs, const std::string& finalOutputPath);

private:
    cv::VideoWriter m_writer;
    std::string m_outputPath;
    bool m_recording;
};

#endif // VIDEO_RECORDER_H
