// MPPalmDet.cpp
//
// Line-for-line C++ translation of mp_palmdet.py (opencv/opencv_zoo, Apache-2.0).
// Preprocess: letterbox-resize (aspect-ratio preserved) into a 192x192 canvas.
// Postprocess: decode SSD-style box/landmark deltas against a fixed anchor grid,
// convert scores with sigmoid, run NMS, and map results back to the original
// image's pixel coordinates.

#include "MPPalmDet.h"

#include <algorithm>
#include <cmath>

#include "palm_anchors.inc"

MPPalmDet::MPPalmDet(const std::string& modelPath, float nmsThreshold, float scoreThreshold, int topK,
                       int backendId, int targetId)
    : model_path_(modelPath),
      nms_threshold_(nmsThreshold),
      score_threshold_(scoreThreshold),
      top_k_(topK),
      backend_id_(backendId),
      target_id_(targetId),
      input_size_(192, 192) {
    model_ = cv::dnn::readNet(model_path_);
    if (model_.empty()) {
        CV_Error(cv::Error::StsError, "MPPalmDet: failed to load model at " + model_path_);
    }
    model_.setPreferableBackend(backend_id_);
    model_.setPreferableTarget(target_id_);
}

void MPPalmDet::setBackendAndTarget(int backendId, int targetId) {
    backend_id_ = backendId;
    target_id_ = targetId;
    model_.setPreferableBackend(backend_id_);
    model_.setPreferableTarget(target_id_);
}

cv::Mat MPPalmDet::preprocess(const cv::Mat& image, cv::Point2i& padBias, float& ratio) const {
    int h = image.rows, w = image.cols;
    ratio = std::min(static_cast<float>(input_size_.width) / h, static_cast<float>(input_size_.width) / w);

    cv::Mat canvas;
    int leftPx192 = 0, topPx192 = 0;
    if (h != input_size_.height || w != input_size_.width) {
        int newH = static_cast<int>(h * ratio);
        int newW = static_cast<int>(w * ratio);
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(newW, newH));
        int padH = input_size_.height - newH;
        int padW = input_size_.width - newW;
        leftPx192 = padW / 2;
        topPx192 = padH / 2;
        int right = padW - leftPx192;
        int bottom = padH - topPx192;
        cv::copyMakeBorder(resized, canvas, topPx192, bottom, leftPx192, right, cv::BORDER_CONSTANT,
                            cv::Scalar(0, 0, 0));
    } else {
        canvas = image;
    }

    // pad_bias converted back to ORIGINAL image pixel units (matches mp_palmdet.py's
    // `pad_bias = (pad_bias / ratio).astype(np.int32)`).
    padBias.x = static_cast<int>(leftPx192 / ratio);
    padBias.y = static_cast<int>(topPx192 / ratio);

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    CV_Assert(rgb.isContinuous());

    int sizes[4] = {1, input_size_.height, input_size_.width, 3};  // NHWC
    cv::Mat blob(4, sizes, CV_32F);
    std::memcpy(blob.data, rgb.data, rgb.total() * rgb.elemSize());
    return blob;
}

std::vector<PalmDetection> MPPalmDet::postprocess(const std::vector<cv::Mat>& outputs, cv::Size originalSize,
                                                    const cv::Point2i& padBias) const {
    // outputs[0]: (1, 2016, 18) = 4 box-delta + 14 landmark-delta, outputs[1]: (1, 2016, 1) score
    const cv::Mat& boxesOut = outputs[0];
    const cv::Mat& scoresOut = outputs[1];
    const int numAnchors = 2016;

    float scale = static_cast<float>(std::max(originalSize.width, originalSize.height));

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> keepAnchorIdx;
    boxes.reserve(numAnchors);
    scores.reserve(numAnchors);

    const float* boxPtr = reinterpret_cast<const float*>(boxesOut.data);
    const float* scorePtr = reinterpret_cast<const float*>(scoresOut.data);

    for (int i = 0; i < numAnchors; ++i) {
        float rawScore = scorePtr[i];
        float score = 1.0f / (1.0f + std::exp(-rawScore));

        const float* box = boxPtr + i * 18;
        float cx = box[0] / input_size_.width + kPalmAnchors[i][0];
        float cy = box[1] / input_size_.height + kPalmAnchors[i][1];
        float w = box[2] / input_size_.width;
        float h = box[3] / input_size_.height;

        float x1 = (cx - w / 2.f) * scale - padBias.x;
        float y1 = (cy - h / 2.f) * scale - padBias.y;
        float x2 = (cx + w / 2.f) * scale - padBias.x;
        float y2 = (cy + h / 2.f) * scale - padBias.y;

        boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
        scores.push_back(score);
    }

    std::vector<int> keepIdx;
    cv::dnn::NMSBoxes(boxes, scores, score_threshold_, nms_threshold_, keepIdx, 1.0f, top_k_);

    std::vector<PalmDetection> results;
    results.reserve(keepIdx.size());
    for (int idx : keepIdx) {
        PalmDetection det;
        det.bboxTopLeft = cv::Point2f(static_cast<float>(boxes[idx].x), static_cast<float>(boxes[idx].y));
        det.bboxBottomRight = cv::Point2f(static_cast<float>(boxes[idx].x + boxes[idx].width),
                                           static_cast<float>(boxes[idx].y + boxes[idx].height));
        det.score = scores[idx];

        const float* box = boxPtr + idx * 18;
        const float* landmarkDelta = box + 4;  // 14 floats: 7 (x,y) pairs
        for (int k = 0; k < 7; ++k) {
            float lx = landmarkDelta[k * 2] / input_size_.width + kPalmAnchors[idx][0];
            float ly = landmarkDelta[k * 2 + 1] / input_size_.height + kPalmAnchors[idx][1];
            det.landmarks[k] = cv::Point2f(lx * scale - padBias.x, ly * scale - padBias.y);
        }
        results.push_back(det);
    }
    return results;
}

std::vector<PalmDetection> MPPalmDet::infer(const cv::Mat& image) {
    cv::Point2i padBias;
    float ratio;
    cv::Mat blob = preprocess(image, padBias, ratio);

    model_.setInput(blob);
    std::vector<cv::Mat> outputs;
    model_.forward(outputs, model_.getUnconnectedOutLayersNames());

    return postprocess(outputs, image.size(), padBias);
}
