// MPHandPose.cpp
//
// Line-for-line C++ translation of mp_handpose.py (opencv/opencv_zoo, Apache-2.0).
// See MPHandPose.h for the public API and landmark layout.
//
// Two different "rotate a point" formulas appear below and are NOT interchangeable:
//   - rotateForward(): standard affine transform M*[x,y,1]^T (used once, while computing
//     the rotated palm bbox from the rotated palm landmarks).
//   - rotateLinearTransposed(): landmarks @ M[:, :2], i.e. uses the transpose of M's
//     rotation block with no translation (used twice, while de-normalizing the model's
//     screen/world landmark outputs). This matches np.dot(points, M) semantics in the
//     original Python exactly, which is genuinely a different (transposed) operation
//     from M @ point -- it is not a bug, just how the reference implementation does it.

#include "MPHandPose.h"

#include <algorithm>
#include <cmath>

const cv::Point2f MPHandPose::kPreShiftVec(0.f, 0.f);
const cv::Point2f MPHandPose::kPalmShiftVec(0.f, -0.4f);
const cv::Point2f MPHandPose::kHandShiftVec(0.f, -0.1f);

MPHandPose::MPHandPose(const std::string& modelPath, float confThreshold, int backendId, int targetId)
    : model_path_(modelPath),
      conf_threshold_(confThreshold),
      backend_id_(backendId),
      target_id_(targetId),
      input_size_(224, 224) {
    model_ = cv::dnn::readNet(model_path_);
    if (model_.empty()) {
        CV_Error(cv::Error::StsError, "MPHandPose: failed to load model at " + model_path_);
    }
    model_.setPreferableBackend(backend_id_);
    model_.setPreferableTarget(target_id_);
}

void MPHandPose::setBackendAndTarget(int backendId, int targetId) {
    backend_id_ = backendId;
    target_id_ = targetId;
    model_.setPreferableBackend(backend_id_);
    model_.setPreferableTarget(target_id_);
}

MPHandPose::CropResult MPHandPose::cropAndPadFromPalm(const cv::Mat& image, cv::Point2f bboxTL,
                                                        cv::Point2f bboxBR, bool forRotation) const {
    // shift
    cv::Point2f wh = bboxBR - bboxTL;
    cv::Point2f shiftVec = forRotation ? kPreShiftVec : kPalmShiftVec;
    cv::Point2f shift(shiftVec.x * wh.x, shiftVec.y * wh.y);
    bboxTL += shift;
    bboxBR += shift;

    // enlarge
    cv::Point2f center = (bboxTL + bboxBR) * 0.5f;
    wh = bboxBR - bboxTL;
    float enlarge = forRotation ? kPreEnlargeFactor : kPalmEnlargeFactor;
    cv::Point2f halfSize(wh.x * enlarge * 0.5f, wh.y * enlarge * 0.5f);

    cv::Point2i tl(static_cast<int>(center.x - halfSize.x), static_cast<int>(center.y - halfSize.y));
    cv::Point2i br(static_cast<int>(center.x + halfSize.x), static_cast<int>(center.y + halfSize.y));

    tl.x = std::clamp(tl.x, 0, image.cols);
    br.x = std::clamp(br.x, 0, image.cols);
    tl.y = std::clamp(tl.y, 0, image.rows);
    br.y = std::clamp(br.y, 0, image.rows);

    int w = std::max(1, br.x - tl.x);
    int h = std::max(1, br.y - tl.y);
    cv::Rect roi(tl.x, tl.y, w, h);
    cv::Mat cropped = image(roi).clone();

    int sideLen;
    if (forRotation) {
        sideLen = static_cast<int>(std::lround(
            std::sqrt(static_cast<double>(cropped.rows) * cropped.rows +
                      static_cast<double>(cropped.cols) * cropped.cols)));
    } else {
        sideLen = std::max(cropped.rows, cropped.cols);
    }

    int padH = std::max(0, sideLen - cropped.rows);
    int padW = std::max(0, sideLen - cropped.cols);
    int left = padW / 2;
    int top = padH / 2;
    int right = padW - left;
    int bottom = padH - top;

    cv::Mat padded;
    cv::copyMakeBorder(cropped, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    CropResult result;
    result.image = padded;
    result.bboxTL = cv::Point2f(static_cast<float>(tl.x), static_cast<float>(tl.y));
    result.bboxBR = cv::Point2f(static_cast<float>(br.x), static_cast<float>(br.y));
    result.bias = cv::Point2i(tl.x - left, tl.y - top);
    return result;
}

MPHandPose::PreprocessResult MPHandPose::preprocess(const cv::Mat& image,
                                                      const std::array<float, 18>& palm) const {
    PreprocessResult out;
    cv::Point2i padBias(0, 0);

    cv::Point2f bboxTL(palm[0], palm[1]);
    cv::Point2f bboxBR(palm[2], palm[3]);

    // 1) crop+pad around the (pre-shift/pre-enlarge) palm box so the whole hand fits
    CropResult cr = cropAndPadFromPalm(image, bboxTL, bboxBR, /*forRotation=*/true);
    cv::Mat img;
    cv::cvtColor(cr.image, img, cv::COLOR_BGR2RGB);
    padBias += cr.bias;

    cv::Point2f biasF(static_cast<float>(padBias.x), static_cast<float>(padBias.y));
    cv::Point2f palmTL = cr.bboxTL - biasF;
    cv::Point2f palmBR = cr.bboxBR - biasF;

    std::array<cv::Point2f, 7> palmLandmarks{};
    for (int i = 0; i < 7; ++i) {
        palmLandmarks[i] = cv::Point2f(palm[4 + i * 2], palm[4 + i * 2 + 1]) - biasF;
    }

    // 2) compute the rotation angle that makes the hand vertical (wrist -> middle-MCP)
    cv::Point2f p1 = palmLandmarks[kPalmBaseIdx];
    cv::Point2f p2 = palmLandmarks[kMiddleFingerBaseIdx];
    double radians = CV_PI / 2.0 - std::atan2(-static_cast<double>(p2.y - p1.y),
                                               static_cast<double>(p2.x - p1.x));
    radians -= 2.0 * CV_PI * std::floor((radians + CV_PI) / (2.0 * CV_PI));
    double angleDeg = radians * 180.0 / CV_PI;

    cv::Point2f rotCenter = (palmTL + palmBR) * 0.5f;
    cv::Mat rotationMatrix = cv::getRotationMatrix2D(rotCenter, angleDeg, 1.0);  // 2x3, CV_64F

    cv::Mat rotatedImage;
    cv::warpAffine(img, rotatedImage, rotationMatrix, img.size());

    double a = rotationMatrix.at<double>(0, 0);
    double b = rotationMatrix.at<double>(0, 1);
    double tx = rotationMatrix.at<double>(0, 2);
    double c = rotationMatrix.at<double>(1, 0);
    double d = rotationMatrix.at<double>(1, 1);
    double ty = rotationMatrix.at<double>(1, 2);

    // rotate the 7 palm landmarks with the SAME forward affine transform used on the image
    // (M * [x, y, 1]^T), then take their bounding box -> the box of interest post-rotation.
    cv::Point2f rTL(1e9f, 1e9f), rBR(-1e9f, -1e9f);
    for (const auto& pt : palmLandmarks) {
        double x = pt.x, y = pt.y;
        float rx = static_cast<float>(x * a + y * b + tx);
        float ry = static_cast<float>(x * c + y * d + ty);
        rTL.x = std::min(rTL.x, rx);
        rTL.y = std::min(rTL.y, ry);
        rBR.x = std::max(rBR.x, rx);
        rBR.y = std::max(rBR.y, ry);
    }

    // 3) crop+pad the rotated (now vertical) hand and resize to the model's 224x224 input
    CropResult cr2 = cropAndPadFromPalm(rotatedImage, rTL, rBR, /*forRotation=*/false);
    cv::Mat resized;
    cv::resize(cr2.image, resized, input_size_, 0, 0, cv::INTER_AREA);
    resized.convertTo(resized, CV_32F, 1.0 / 255.0);
    CV_Assert(resized.isContinuous());

    int sizes[4] = {1, input_size_.height, input_size_.width, 3};  // NHWC, matches ONNX input
    cv::Mat blob(4, sizes, CV_32F);
    std::memcpy(blob.data, resized.data, resized.total() * resized.elemSize());

    out.blob = blob;
    out.rotatedBboxTL = cr2.bboxTL;
    out.rotatedBboxBR = cr2.bboxBR;
    out.angleDeg = angleDeg;
    out.rotationMatrix = rotationMatrix;
    out.padBias = padBias;
    return out;
}

std::optional<HandPoseResult> MPHandPose::postprocess(const std::vector<cv::Mat>& outputs,
                                                        const PreprocessResult& pre) const {
    // ONNX output order (verified against the model graph): landmarks(1,63), conf(1,1),
    // handedness(1,1), landmarks_world(1,63) -- matches mp_handpose.py's unpacking order.
    float conf = outputs[1].at<float>(0);
    if (conf < conf_threshold_) return std::nullopt;

    cv::Mat landmarksMat = outputs[0].reshape(1, 21);  // 21x3
    cv::Mat worldMat = outputs[3].reshape(1, 21);       // 21x3
    float handedness = outputs[2].at<float>(0);

    std::array<cv::Point3f, 21> landmarks{};
    std::array<cv::Point3f, 21> world{};
    for (int i = 0; i < 21; ++i) {
        landmarks[i] = cv::Point3f(landmarksMat.at<float>(i, 0), landmarksMat.at<float>(i, 1),
                                    landmarksMat.at<float>(i, 2));
        world[i] = cv::Point3f(worldMat.at<float>(i, 0), worldMat.at<float>(i, 1), worldMat.at<float>(i, 2));
    }

    // de-normalize screen landmarks: shift to input-size center, scale by the crop's size ratio
    cv::Point2f whRot = pre.rotatedBboxBR - pre.rotatedBboxTL;
    float scaleFactor = std::max(whRot.x / input_size_.width, whRot.y / input_size_.height);
    for (int i = 0; i < 21; ++i) {
        landmarks[i].x = (landmarks[i].x - input_size_.width / 2.0f) * scaleFactor;
        landmarks[i].y = (landmarks[i].y - input_size_.height / 2.0f) * scaleFactor;
        landmarks[i].z *= scaleFactor;
    }

    // undo the earlier image rotation using the rotation-only (transposed, no-translation)
    // form -- see file header for why this differs from the forward-transform used above.
    double a = pre.rotationMatrix.at<double>(0, 0);
    double b = pre.rotationMatrix.at<double>(0, 1);
    double c = pre.rotationMatrix.at<double>(1, 0);
    double d = pre.rotationMatrix.at<double>(1, 1);

    std::array<cv::Point2f, 21> rotatedXY{};
    std::array<cv::Point2f, 21> rotatedWorldXY{};
    for (int i = 0; i < 21; ++i) {
        double x = landmarks[i].x, y = landmarks[i].y;
        rotatedXY[i] = cv::Point2f(static_cast<float>(x * a + y * c), static_cast<float>(x * b + y * d));
        double wx = world[i].x, wy = world[i].y;
        rotatedWorldXY[i] =
            cv::Point2f(static_cast<float>(wx * a + wy * c), static_cast<float>(wx * b + wy * d));
    }

    // invert the warpAffine rotation to map the rotated box's center back to image space
    double tx = pre.rotationMatrix.at<double>(0, 2);
    double ty = pre.rotationMatrix.at<double>(1, 2);
    double itx = -(a * tx + c * ty);
    double ity = -(b * tx + d * ty);

    cv::Point2f rotBboxCenter = (pre.rotatedBboxTL + pre.rotatedBboxBR) * 0.5f;
    double origCenterX = rotBboxCenter.x * a + rotBboxCenter.y * c + itx;
    double origCenterY = rotBboxCenter.x * b + rotBboxCenter.y * d + ity;

    std::array<cv::Point2f, 21> finalXY{};
    for (int i = 0; i < 21; ++i) {
        finalXY[i].x = rotatedXY[i].x + static_cast<float>(origCenterX) + pre.padBias.x;
        finalXY[i].y = rotatedXY[i].y + static_cast<float>(origCenterY) + pre.padBias.y;
    }

    // hand bounding box from the final screen landmarks, then shift+enlarge like the palm box
    cv::Point2f bboxTL = finalXY[0], bboxBR = finalXY[0];
    for (const auto& p : finalXY) {
        bboxTL.x = std::min(bboxTL.x, p.x);
        bboxTL.y = std::min(bboxTL.y, p.y);
        bboxBR.x = std::max(bboxBR.x, p.x);
        bboxBR.y = std::max(bboxBR.y, p.y);
    }
    cv::Point2f wh = bboxBR - bboxTL;
    cv::Point2f shift(kHandShiftVec.x * wh.x, kHandShiftVec.y * wh.y);
    bboxTL += shift;
    bboxBR += shift;
    cv::Point2f center = (bboxTL + bboxBR) * 0.5f;
    wh = bboxBR - bboxTL;
    cv::Point2f half(wh.x * kHandEnlargeFactor * 0.5f, wh.y * kHandEnlargeFactor * 0.5f);
    bboxTL = center - half;
    bboxBR = center + half;

    HandPoseResult res;
    res.bboxTopLeft = bboxTL;
    res.bboxBottomRight = bboxBR;
    for (int i = 0; i < 21; ++i) {
        res.landmarks[i] = cv::Point3f(finalXY[i].x, finalXY[i].y, landmarks[i].z);
        res.landmarksWorld[i] = cv::Point3f(rotatedWorldXY[i].x, rotatedWorldXY[i].y, world[i].z);
    }
    res.handedness = handedness;
    res.confidence = conf;
    return res;
}

std::optional<HandPoseResult> MPHandPose::infer(const cv::Mat& image, const std::array<float, 18>& palm) {
    PreprocessResult pre = preprocess(image, palm);
    model_.setInput(pre.blob);
    std::vector<cv::Mat> outputs;
    model_.forward(outputs, model_.getUnconnectedOutLayersNames());
    return postprocess(outputs, pre);
}