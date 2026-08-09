#include "DrawingCanvas.h"
#include <cmath>

DrawingCanvas::DrawingCanvas(int width, int height)
    : m_width(width), m_height(height),
      m_isNewStroke(true),
      m_brushColor(cv::Scalar(0, 255, 255)), // Default: Yellow
      m_brushThickness(5),
      m_lastSmoothedPoint(0.0f, 0.0f),
      m_hasLastSmoothed(false),
      m_smoothingFactor(0.3) { // 0.3 means 30% new point, 70% history
}

DrawingCanvas::~DrawingCanvas() {
}

void DrawingCanvas::addPoint(cv::Point2f pt) {
    // If we have just started or requested a new stroke, initialize a new vector
    if (m_strokes.empty() || m_isNewStroke) {
        m_strokes.push_back(std::vector<cv::Point2f>());
        m_isNewStroke = false;
        m_lastSmoothedPoint = pt;
        m_hasLastSmoothed = true;
        m_strokes.back().push_back(pt);
        return;
    }

    // Filter out sudden jumps (e.g. tracking glitch)
    if (m_hasLastSmoothed) {
        double dx = pt.x - m_lastSmoothedPoint.x;
        double dy = pt.y - m_lastSmoothedPoint.y;
        double dist = std::sqrt(dx * dx + dy * dy);

        // If distance is too large, it is likely a tracking glitch.
        // We break the stroke and start a new one to prevent drawing ugly lines across the canvas.
        if (dist > 120.0) {
            endStroke();
            addPoint(pt);
            return;
        }

        // Apply Exponential Moving Average (EMA) smoothing
        cv::Point2f smoothedPt;
        smoothedPt.x = static_cast<float>(m_smoothingFactor * pt.x + (1.0 - m_smoothingFactor) * m_lastSmoothedPoint.x);
        smoothedPt.y = static_cast<float>(m_smoothingFactor * pt.y + (1.0 - m_smoothingFactor) * m_lastSmoothedPoint.y);

        m_lastSmoothedPoint = smoothedPt;
        m_strokes.back().push_back(smoothedPt);
    } else {
        m_lastSmoothedPoint = pt;
        m_hasLastSmoothed = true;
        m_strokes.back().push_back(pt);
    }
}

void DrawingCanvas::endStroke() {
    m_isNewStroke = true;
    m_hasLastSmoothed = false;
}

void DrawingCanvas::clear() {
    m_strokes.clear();
    m_isNewStroke = true;
    m_hasLastSmoothed = false;
}

void DrawingCanvas::undo() {
    if (!m_strokes.empty()) {
        m_strokes.pop_back();
    }
    m_isNewStroke = true;
    m_hasLastSmoothed = false;
}

void DrawingCanvas::setBrushColor(cv::Scalar color) {
    m_brushColor = color;
}

cv::Scalar DrawingCanvas::getBrushColor() const {
    return m_brushColor;
}

void DrawingCanvas::setBrushThickness(int thickness) {
    m_brushThickness = (thickness < 1) ? 1 : thickness;
}

int DrawingCanvas::getBrushThickness() const {
    return m_brushThickness;
}

const std::vector<std::vector<cv::Point2f>>& DrawingCanvas::getStrokes() const {
    return m_strokes;
}

void DrawingCanvas::resize(int width, int height) {
    m_width = width;
    m_height = height;
}

void DrawingCanvas::draw(cv::Mat& frame) const {
    if (frame.empty()) return;

    for (const auto& stroke : m_strokes) {
        if (stroke.empty()) continue;

        if (stroke.size() == 1) {
            cv::circle(frame, stroke[0], m_brushThickness / 2, m_brushColor, -1, cv::LINE_AA);
        } else {
            for (size_t i = 1; i < stroke.size(); ++i) {
                // Use cv::LINE_AA (anti-aliased) for ultra-smooth premium look
                cv::line(frame, stroke[i - 1], stroke[i], m_brushColor, m_brushThickness, cv::LINE_AA);
            }
        }
    }
}

std::vector<std::vector<cv::Point2f>> DrawingCanvas::getTransformedStrokes(const cv::Mat& transformMatrix) const {
    std::vector<std::vector<cv::Point2f>> transformedStrokes;
    
    for (const auto& stroke : m_strokes) {
        if (stroke.empty()) continue;
        
        std::vector<cv::Point2f> transStroke;
        // Transform the sequence of 2D points using 2x3 affine matrix
        cv::transform(stroke, transStroke, transformMatrix);
        transformedStrokes.push_back(transStroke);
    }
    
    return transformedStrokes;
}

bool DrawingCanvas::saveImage(const std::string& filename, cv::Scalar bgColor) const {
    cv::Mat canvas = cv::Mat(m_height, m_width, CV_8UC3, bgColor);
    draw(canvas);
    return cv::imwrite(filename, canvas);
}
