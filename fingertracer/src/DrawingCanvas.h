#ifndef DRAWING_CANVAS_H
#define DRAWING_CANVAS_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

class DrawingCanvas {
public:
    DrawingCanvas(int width = 640, int height = 480);
    ~DrawingCanvas();

    // Add a coordinate point to the current stroke
    void addPoint(cv::Point2f pt);
    
    // Complete the current stroke (e.g. finger lost)
    void endStroke();
    
    // Clear all strokes
    void clear();
    
    // Undo the last stroke
    void undo();

    // Setters / Getters
    void setBrushColor(cv::Scalar color);
    cv::Scalar getBrushColor() const;
    
    void setBrushThickness(int thickness);
    int getBrushThickness() const;
    
    const std::vector<std::vector<cv::Point2f>>& getStrokes() const;
    
    // Resize the canvas boundary coordinates
    void resize(int width, int height);

    // Draw the strokes on an input frame
    void draw(cv::Mat& frame) const;

    // Apply translation, rotation, or scaling to all strokes using an affine transformation matrix
    std::vector<std::vector<cv::Point2f>> getTransformedStrokes(const cv::Mat& transformMatrix) const;

    // Save the drawn lines to an image file (e.g. PNG or JPG)
    bool saveImage(const std::string& filename, cv::Scalar bgColor = cv::Scalar(0, 0, 0)) const;

private:
    int m_width;
    int m_height;
    
    // A drawing contains multiple strokes, and each stroke contains a sequence of points
    std::vector<std::vector<cv::Point2f>> m_strokes;
    bool m_isNewStroke;

    cv::Scalar m_brushColor;
    int m_brushThickness;

    // For exponential smoothing
    cv::Point2f m_lastSmoothedPoint;
    bool m_hasLastSmoothed;
    double m_smoothingFactor; // Alpha parameter for exponential moving average
};

#endif // DRAWING_CANVAS_H
