#ifndef BACKGROUND_SOURCE_H
#define BACKGROUND_SOURCE_H

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

enum class BackgroundType { NONE, IMAGE, VIDEO };

// Loads a background (still image or video) and, for video, lets the user
// interactively trim it in an OpenCV preview window before it's used.
//
// LIMITATION: the whole clip is decoded into memory up front so we can scrub
// back and forth freely (OpenCV's VideoCapture seeking is unreliable on many
// codecs). This is fine for short clips (a few tens of seconds) but is not
// suitable for long videos - loading is capped at maxFrames to protect
// against accidentally loading a huge file.
class BackgroundSource {
public:
    BackgroundSource();

    // Loads a still image as the background.
    bool loadImage(const std::string& filepath);

    // Loads a video, opens an interactive trim window, and keeps only the
    // trimmed frame range. targetSize is the output frame size everything
    // will be resized to. Returns false if the file couldn't be opened.
    bool loadVideoWithTrim(const std::string& filepath, cv::Size targetSize,
                            int maxFrames = 1800 /* ~60s at 30fps */);

    // Returns the current background frame, resized to targetSize, and
    // advances video playback (looping) by one frame. For a still image,
    // always returns the same frame.
    cv::Mat getFrame(cv::Size targetSize);

    // Returns the current frame WITHOUT advancing playback - used for static
    // preview windows (e.g. the post-recording edit screen).
    cv::Mat peekFrame(cv::Size targetSize) const;

    // Restarts video playback at frame 0. Call before a fresh render pass
    // (e.g. export) so background looping is reproducible.
    void reset();

    bool hasBackground() const;
    BackgroundType getType() const;

private:
    BackgroundType m_type;
    cv::Mat m_image;
    std::vector<cv::Mat> m_videoFrames;
    size_t m_playbackIndex;

    // Runs the scrub/trim UI over a full frame buffer, returns the trimmed
    // sub-range (may be the full range if the user cancels/skips).
    std::vector<cv::Mat> runTrimUI(const std::vector<cv::Mat>& frames, double sourceFps);
};

#endif // BACKGROUND_SOURCE_H
