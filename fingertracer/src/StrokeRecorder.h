#ifndef STROKE_RECORDER_H
#define STROKE_RECORDER_H

#include <opencv2/opencv.hpp>
#include <vector>

// A single raw fingertip sample captured during recording.
struct RawPoint {
    cv::Point2f pt;
    long timestampMs; // milliseconds since recording started
};

// Records the raw fingertip path (with timestamps) during the "just trace
// finger" capture phase, completely separate from the on-screen smoothed
// preview (DrawingCanvas). Keeping the raw log separate lets the export pass
// replay the exact same writing motion, at the exact speed it happened,
// through a *fresh* DrawingCanvas after the user has picked font/particle
// settings - so editing those settings never requires re-recording.
class StrokeRecorder {
public:
    StrokeRecorder();

    // Call every frame the fingertip is detected.
    void addPoint(const cv::Point2f& pt, long timestampMs);

    // Call when the fingertip is lost (mirrors DrawingCanvas::endStroke).
    void endStroke();

    // Removes the last stroke (mirrors DrawingCanvas::undo). Safe to call
    // even if empty.
    void undo();

    void clear();

    bool isEmpty() const;

    // Timestamp of the very last recorded point, i.e. total recording length.
    long getDurationMs() const;

    const std::vector<std::vector<RawPoint>>& getStrokes() const;

private:
    std::vector<std::vector<RawPoint>> m_strokes;
    bool m_needNewStroke;
};

#endif // STROKE_RECORDER_H
