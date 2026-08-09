#ifndef BIRTHDAY_CARD_H
#define BIRTHDAY_CARD_H

#include <opencv2/opencv.hpp>
#include <string>
#include "DrawingCanvas.h"

// Renders the greeting text and supports partial (replay-style) stroke
// drawing. Background compositing now lives in BackgroundSource, and the
// caller (main.cpp) is responsible for drawing the background frame before
// calling into this class.
class BirthdayCard {
public:
    BirthdayCard();
    ~BirthdayCard();

    // Draw only a portion of the recorded points (used for replay animation)
    void drawPartial(cv::Mat& targetFrame, const DrawingCanvas& canvas, int maxPoints) const;

    // Helper to get total number of points across all strokes
    int getTotalPointCount(const DrawingCanvas& canvas) const;

    // Add a text message (e.g. "Happy Birthday") using built-in OpenCV fonts
    void addGreetingText(cv::Mat& frame, const std::string& text, int fontStyleIndex, cv::Scalar color) const;

    // Storybook-style greeting: cursive script font with a soft glow, a
    // top-to-bottom gradient fill (defaults to gold-to-cream), a drop
    // shadow, and a thin dark outline so the strokes stay readable.
    void addFairytaleGreeting(cv::Mat& frame, const std::string& text,
        cv::Scalar topColor = cv::Scalar(60, 220, 255),
        cv::Scalar bottomColor = cv::Scalar(210, 245, 255)) const;
};

#endif // BIRTHDAY_CARD_H