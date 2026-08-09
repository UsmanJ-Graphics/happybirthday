#include "BirthdayCard.h"

BirthdayCard::BirthdayCard() {
}

BirthdayCard::~BirthdayCard() {
}

void BirthdayCard::drawPartial(cv::Mat& targetFrame, const DrawingCanvas& canvas, int maxPoints) const {
    const auto& strokes = canvas.getStrokes();
    int pointsDrawn = 0;
    int thickness = canvas.getBrushThickness();
    cv::Scalar color = canvas.getBrushColor();

    for (const auto& stroke : strokes) {
        if (stroke.empty()) continue;
        if (pointsDrawn >= maxPoints) break;

        int pointsToDraw = static_cast<int>(stroke.size());
        if (pointsDrawn + pointsToDraw > maxPoints) {
            pointsToDraw = maxPoints - pointsDrawn;
        }

        if (pointsToDraw == 1) {
            cv::circle(targetFrame, stroke[0], thickness / 2, color, -1, cv::LINE_AA);
        }
        else if (pointsToDraw > 1) {
            for (int i = 1; i < pointsToDraw; ++i) {
                cv::line(targetFrame, stroke[i - 1], stroke[i], color, thickness, cv::LINE_AA);
            }
        }

        pointsDrawn += pointsToDraw;
    }
}

int BirthdayCard::getTotalPointCount(const DrawingCanvas& canvas) const {
    const auto& strokes = canvas.getStrokes();
    int total = 0;
    for (const auto& stroke : strokes) {
        total += static_cast<int>(stroke.size());
    }
    return total;
}

void BirthdayCard::addGreetingText(cv::Mat& frame, const std::string& text, int fontStyleIndex, cv::Scalar color) const {
    if (frame.empty() || text.empty()) return;

    int fontFace = cv::FONT_HERSHEY_SIMPLEX;
    switch (fontStyleIndex) {
    case 0: fontFace = cv::FONT_HERSHEY_SIMPLEX; break;
    case 1: fontFace = cv::FONT_HERSHEY_COMPLEX; break;
    case 2: fontFace = cv::FONT_HERSHEY_DUPLEX; break;
    case 3: fontFace = cv::FONT_HERSHEY_SCRIPT_SIMPLEX; break;
    case 4: fontFace = cv::FONT_HERSHEY_SCRIPT_COMPLEX; break;
    default: fontFace = cv::FONT_HERSHEY_SIMPLEX; break;
    }

    double fontScale = 1.3;
    int thickness = 2;
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, fontFace, fontScale, thickness, &baseline);

    cv::Point textOrg((frame.cols - textSize.width) / 2, frame.rows - 60);

    cv::putText(frame, text, textOrg + cv::Point(2, 2), fontFace, fontScale, cv::Scalar(10, 10, 10), thickness + 1, cv::LINE_AA);
    cv::putText(frame, text, textOrg, fontFace, fontScale, color, thickness, cv::LINE_AA);
}

void BirthdayCard::addFairytaleGreeting(cv::Mat& frame, const std::string& text,
    cv::Scalar topColor, cv::Scalar bottomColor) const {
    if (frame.empty() || text.empty()) return;

    const int fontFace = cv::FONT_HERSHEY_SCRIPT_COMPLEX; // closest built-in cursive/storybook font
    const double fontScale = 1.6;
    const int thickness = 3;
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, fontFace, fontScale, thickness, &baseline);
    cv::Point textOrg((frame.cols - textSize.width) / 2, frame.rows - 60);

    // --- soft glow behind the letters, tinted with the chosen top color ---
    cv::Mat glow = cv::Mat::zeros(frame.size(), CV_8UC3);
    cv::putText(glow, text, textOrg, fontFace, fontScale, topColor, thickness + 4, cv::LINE_AA);
    cv::GaussianBlur(glow, glow, cv::Size(0, 0), 5.0);
    cv::addWeighted(frame, 1.0, glow, 0.6, 0.0, frame);

    // --- drop shadow for depth ---
    cv::putText(frame, text, textOrg + cv::Point(3, 3), fontFace, fontScale,
        cv::Scalar(10, 10, 10), thickness + 1, cv::LINE_AA);

    // --- top-to-bottom gradient fill, masked to the glyphs only ---
    cv::Mat mask = cv::Mat::zeros(frame.size(), CV_8UC1);
    cv::putText(mask, text, textOrg, fontFace, fontScale, cv::Scalar(255), thickness, cv::LINE_AA);

    cv::Mat gradient = cv::Mat::zeros(frame.size(), CV_8UC3);
    int top = std::max(0, textOrg.y - textSize.height - 5);
    int bottom = std::min(frame.rows - 1, textOrg.y + baseline + 5);
    for (int y = top; y <= bottom; ++y) {
        double t = static_cast<double>(y - top) / std::max(1, bottom - top);
        cv::Scalar row = topColor * (1.0 - t) + bottomColor * t;
        gradient.row(y).setTo(row);
    }
    gradient.copyTo(frame, mask);

    // --- thin dark outline so the cursive strokes stay crisp/readable ---
    cv::putText(frame, text, textOrg, fontFace, fontScale, cv::Scalar(40, 30, 10), 1, cv::LINE_AA);
}