#include "StrokeRecorder.h"

StrokeRecorder::StrokeRecorder() : m_needNewStroke(true) {
}

void StrokeRecorder::addPoint(const cv::Point2f& pt, long timestampMs) {
    if (m_needNewStroke || m_strokes.empty()) {
        m_strokes.push_back(std::vector<RawPoint>());
        m_needNewStroke = false;
    }
    m_strokes.back().push_back(RawPoint{pt, timestampMs});
}

void StrokeRecorder::endStroke() {
    m_needNewStroke = true;
}

void StrokeRecorder::undo() {
    if (!m_strokes.empty()) {
        m_strokes.pop_back();
    }
    m_needNewStroke = true;
}

void StrokeRecorder::clear() {
    m_strokes.clear();
    m_needNewStroke = true;
}

bool StrokeRecorder::isEmpty() const {
    return m_strokes.empty();
}

long StrokeRecorder::getDurationMs() const {
    if (m_strokes.empty()) return 0;
    const auto& lastStroke = m_strokes.back();
    if (lastStroke.empty()) return 0;
    return lastStroke.back().timestampMs;
}

const std::vector<std::vector<RawPoint>>& StrokeRecorder::getStrokes() const {
    return m_strokes;
}
