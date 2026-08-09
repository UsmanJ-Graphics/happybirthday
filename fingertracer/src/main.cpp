#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cctype>

#include "HandTracker.h"
#include "DrawingCanvas.h"
#include "BirthdayCard.h"
#include "AudioManager.h"
#include "ParticleSystem.h"
#include "BackgroundSource.h"
#include "VideoRecorder.h"
#include "StrokeRecorder.h"

using namespace cv;
using namespace std;

const int CANVAS_WIDTH = 640;
const int CANVAS_HEIGHT = 480;
const double RECORD_FPS = 20.0;
const long TAIL_HOLD_MS = 2500; // how long the finished card holds at the end of export
const long MAX_INTER_STROKE_GAP_MS = 400; // cap on the pause replayed between strokes on export

// ---------- small console helpers ----------

string promptLine(const string& prompt) {
    cout << prompt;
    string line;
    getline(cin, line);
    return line;
}

bool endsWithAny(const string& path, const vector<string>& exts) {
    string lower = path;
    transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return tolower(c); });
    for (const auto& ext : exts) {
        if (lower.size() >= ext.size() &&
            lower.compare(lower.size() - ext.size(), ext.size(), ext) == 0) {
            return true;
        }
    }
    return false;
}

bool looksLikeVideo(const string& path) {
    return endsWithAny(path, { ".mp4", ".avi", ".mov", ".mkv", ".wmv" });
}

// The recorder captures real elapsed time, including pauses where the pen
// was "lifted" (finger curled) or the hand tracker briefly lost the hand
// while you moved between letters. Replayed verbatim, those pauses can
// stretch into long dead stretches of video, especially if tracking drops
// out for a second or two. This keeps the timing *within* each stroke
// completely untouched (so your actual writing speed looks natural), but
// clamps any single gap *between* strokes down to maxGapMs, shifting every
// timestamp after it back by the amount trimmed.
vector<vector<RawPoint>> compressInterStrokeGaps(const vector<vector<RawPoint>>& strokes, long maxGapMs) {
    vector<vector<RawPoint>> out;
    out.reserve(strokes.size());

    long timeShift = 0;        // cumulative ms removed so far
    long prevStrokeEndMs = -1; // end timestamp of previous stroke, in ORIGINAL time

    for (const auto& stroke : strokes) {
        if (stroke.empty()) {
            out.push_back(stroke);
            continue;
        }

        if (prevStrokeEndMs >= 0) {
            long gap = stroke.front().timestampMs - prevStrokeEndMs;
            if (gap > maxGapMs) {
                timeShift += (gap - maxGapMs);
            }
        }

        vector<RawPoint> adjusted;
        adjusted.reserve(stroke.size());
        for (const auto& p : stroke) {
            adjusted.push_back(RawPoint{ p.pt, p.timestampMs - timeShift });
        }
        out.push_back(adjusted);

        prevStrokeEndMs = stroke.back().timestampMs;
    }

    return out;
}

// Minimal, unobtrusive recording indicator - just a dot, nothing else.
void drawRecordingHUD(Mat& frame, bool fingerDetected) {
    circle(frame, Point(frame.cols - 20, 20), 6, Scalar(0, 0, 255), -1, LINE_AA); // REC dot
    Scalar dotColor = fingerDetected ? Scalar(0, 255, 0) : Scalar(0, 0, 255);
    circle(frame, Point(20, 20), 5, dotColor, -1, LINE_AA); // finger status dot
}

int main() {
    cout << "\n==============================================" << endl;
    cout << "  FINGER-WRITING BIRTHDAY VIDEO CREATOR" << endl;
    cout << "==============================================" << endl;
    cout << "NOTE: adding audio to the final video requires ffmpeg.exe on your PATH." << endl;
    cout << "If it isn't found, you'll get a silent video plus instructions to mux it yourself.\n" << endl;

    // Diagnostic: show exactly which video I/O backends this OpenCV build
    // actually has, so a "could not open video" error can be root-caused
    // instead of guessed at.
    {
        string buildInfo = getBuildInformation();
        size_t vioPos = buildInfo.find("Video I/O:");
        if (vioPos != string::npos) {
            size_t nextSection = buildInfo.find("\n\n", vioPos);
            cout << buildInfo.substr(vioPos, (nextSection == string::npos ? buildInfo.size() : nextSection) - vioPos)
                << "\n" << endl;
        }
    }

    // ---------- 1. Import background ----------
    BackgroundSource background;
    while (true) {
        string bgPath = promptLine("Import background image or video (leave empty to skip): ");
        if (bgPath.empty()) {
            cout << "No background - using a plain black canvas." << endl;
            break;
        }

        bool ok;
        if (looksLikeVideo(bgPath)) {
            cout << "Loading video... a trim window will open." << endl;
            ok = background.loadVideoWithTrim(bgPath, Size(CANVAS_WIDTH, CANVAS_HEIGHT));
        }
        else {
            ok = background.loadImage(bgPath);
        }

        if (ok) break;
        cout << "Could not load that file. Try again or leave empty to skip." << endl;
    }

    // ---------- 2. Webcam ----------
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Error: Could not open camera. Please make sure a webcam is connected." << endl;
        return -1;
    }
    cap.set(CAP_PROP_FRAME_WIDTH, CANVAS_WIDTH);
    cap.set(CAP_PROP_FRAME_HEIGHT, CANVAS_HEIGHT);

    HandTracker tracker;
    if (!tracker.isReady()) {
        cerr << "Error: Could not load the hand-tracking models. Make sure "
            << "palm_detection_mediapipe_2023feb.onnx and handpose_estimation_mediapipe_2023feb.onnx "
            << "are next to the executable." << endl;
        return -1;
    }

    // ---------- 3. Recording: just trace the finger, nothing else on screen ----------
    DrawingCanvas canvas(CANVAS_WIDTH, CANVAS_HEIGHT);
    StrokeRecorder strokeLog;

    cout << "\nPoint your index finger up to write. Fold it to lift the pen." << endl;
    cout << "C: Clear   U: Undo   ENTER: Stop recording   ESC: Cancel\n" << endl;

    auto recordingStart = chrono::steady_clock::now();
    bool finished = false;
    bool cancelled = false;

    while (!finished && !cancelled) {
        Mat frame;
        cap >> frame;
        if (frame.empty()) {
            cerr << "Error: Captured empty frame." << endl;
            break;
        }
        flip(frame, frame, 1);
        tracker.detectHand(frame);

        long elapsedMs = chrono::duration_cast<chrono::milliseconds>(
            chrono::steady_clock::now() - recordingStart).count();

        if (tracker.isDetected()) {
            Point2f tip = tracker.getFingerTip();
            canvas.addPoint(tip);
            strokeLog.addPoint(tip, elapsedMs);
        }
        else {
            canvas.endStroke();
            strokeLog.endStroke();
        }

        Mat displayFrame = background.hasBackground()
            ? background.getFrame(Size(CANVAS_WIDTH, CANVAS_HEIGHT))
            : Mat::zeros(CANVAS_HEIGHT, CANVAS_WIDTH, CV_8UC3);
        canvas.draw(displayFrame);
        drawRecordingHUD(displayFrame, tracker.isDetected());
        imshow("Finger-Writing Birthday Card", displayFrame);

        int key = waitKey(30);
        if (key == 27) {
            cancelled = true;
        }
        else if (key == 13) {
            finished = true;
        }
        else if (key == 'c' || key == 'C') {
            canvas.clear();
            strokeLog.clear();
        }
        else if (key == 'u' || key == 'U') {
            canvas.undo();
            strokeLog.undo();
        }
    }

    destroyAllWindows();

    if (cancelled) {
        cap.release();
        cout << "Cancelled - no output video was produced." << endl;
        return 0;
    }

    cap.release(); // camera is no longer needed after this point

    // ---------- 4. Edit: color, particles, text - on a static preview ----------
    string greetingText = "Happy Birthday!";
    bool particlesEnabled = true;
    BirthdayCard card;

    // Gold/cream by default, but cycle-able with 'C'. Colors are cv::Scalar
    // in OpenCV's native BGR order, not RGB -- (blue, green, red).
    struct TextPalette { cv::Scalar top; cv::Scalar bottom; const char* name; };
    const TextPalette kPalettes[] = {
        { Scalar(60, 220, 255),  Scalar(210, 245, 255), "Gold"      },
        { Scalar(180, 105, 255), Scalar(230, 200, 255), "Rose Gold" },
        { Scalar(220, 220, 220), Scalar(255, 255, 255), "Silver"    },
        { Scalar(120, 200, 90),  Scalar(200, 255, 190), "Emerald"   },
        { Scalar(255, 140, 60),  Scalar(255, 210, 180), "Sky Blue"  },
        { Scalar(60, 60, 220),   Scalar(180, 180, 255), "Ruby"      },
    };
    const int kNumPalettes = sizeof(kPalettes) / sizeof(kPalettes[0]);
    int colorIndex = 0;

    background.reset(); // so the preview (and later export) start from the same frame
    Mat previewBg = background.hasBackground()
        ? background.peekFrame(Size(CANVAS_WIDTH, CANVAS_HEIGHT))
        : Mat::zeros(CANVAS_HEIGHT, CANVAS_WIDTH, CV_8UC3);

    cout << "\nEdit your card:  C: cycle text color   P: toggle sparkle effect   T: edit text   ENTER: continue   ESC: cancel\n" << endl;

    const string editWin = "Edit Card";
    namedWindow(editWin, WINDOW_AUTOSIZE);
    bool editing = true;
    bool editCancelled = false;

    while (editing) {
        Mat preview = previewBg.clone();
        canvas.draw(preview);

        if (particlesEnabled) {
            // Static preview: show one full sparkle pass along the whole drawing
            ParticleSystem previewParticles;
            for (const auto& stroke : canvas.getStrokes()) {
                for (const auto& pt : stroke) {
                    previewParticles.spawnBurst(pt, 1);
                }
            }
            previewParticles.render(preview);
        }

        card.addFairytaleGreeting(preview, greetingText, kPalettes[colorIndex].top, kPalettes[colorIndex].bottom);

        Mat overlay = preview.clone();
        rectangle(overlay, Point(0, preview.rows - 26), Point(preview.cols, preview.rows), Scalar(20, 20, 20), -1);
        addWeighted(overlay, 0.65, preview, 0.35, 0, preview);
        putText(preview, "C:Color:" + string(kPalettes[colorIndex].name) + "  P:Sparkles:" + string(particlesEnabled ? "On" : "Off") + "  T:Text  ENTER:Continue  ESC:Cancel",
            Point(10, preview.rows - 8), FONT_HERSHEY_SIMPLEX, 0.42, Scalar(255, 255, 255), 1, LINE_AA);

        imshow(editWin, preview);
        int key = waitKey(30);

        if (key == 27) {
            editCancelled = true;
            editing = false;
        }
        else if (key == 13) {
            editing = false;
        }
        else if (key == 'c' || key == 'C') {
            colorIndex = (colorIndex + 1) % kNumPalettes;
        }
        else if (key == 'p' || key == 'P') {
            particlesEnabled = !particlesEnabled;
        }
        else if (key == 't' || key == 'T') {
            string newText = promptLine("Enter new greeting text: ");
            if (!newText.empty()) greetingText = newText;
        }
    }
    destroyWindow(editWin);

    if (editCancelled) {
        cout << "Cancelled - no output video was produced." << endl;
        return 0;
    }

    // ---------- 5. Audio ----------
    string audioPath = promptLine("\nEnter background audio path (mp3/wav), or leave empty to skip: ");
    long audioStartMs = 0, audioEndMs = 0;
    bool useAudio = false;

    AudioManager audio;
    if (!audioPath.empty() && audio.load(audioPath)) {
        long durationMs = audio.getDurationMs();
        if (durationMs <= 0) durationMs = 60000;

        const string audioWin = "Trim Audio";
        namedWindow(audioWin, WINDOW_AUTOSIZE);
        long inMs = 0, outMs = durationMs;
        bool confirmed = false;
        bool skipped = false;

        while (!confirmed && !skipped) {
            Mat panel = Mat::zeros(200, 640, CV_8UC3);
            panel.setTo(Scalar(30, 30, 30));
            long posMs = audio.getPositionMs();

            stringstream l1, l2, l3;
            l1 << "Position: " << (posMs / 1000.0) << "s / " << (durationMs / 1000.0) << "s   ["
                << (audio.isPlaying() ? "PLAYING" : "PAUSED") << "]";
            l2 << "IN=" << (inMs / 1000.0) << "s   OUT=" << (outMs / 1000.0) << "s";
            l3 << "SPACE:play/pause  Left/Right:seek 2s  I:set in  O:set out  ENTER:confirm  ESC:skip audio";

            putText(panel, l1.str(), Point(15, 40), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(255, 255, 255), 1, LINE_AA);
            putText(panel, l2.str(), Point(15, 75), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(180, 255, 180), 1, LINE_AA);
            putText(panel, l3.str(), Point(15, 110), FONT_HERSHEY_SIMPLEX, 0.42, Scalar(200, 200, 255), 1, LINE_AA);

            int barY = 150;
            line(panel, Point(15, barY), Point(625, barY), Scalar(90, 90, 90), 3);
            auto msToX = [&](long ms) { return 15 + static_cast<int>(610.0 * ms / std::max<long>(1, durationMs)); };
            line(panel, Point(msToX(inMs), barY - 8), Point(msToX(inMs), barY + 8), Scalar(0, 255, 0), 2);
            line(panel, Point(msToX(outMs), barY - 8), Point(msToX(outMs), barY + 8), Scalar(0, 0, 255), 2);
            circle(panel, Point(msToX(posMs), barY), 5, Scalar(0, 255, 255), -1, LINE_AA);

            imshow(audioWin, panel);
            int key = waitKey(150);

            if (key == 27) {
                skipped = true;
            }
            else if (key == 13) {
                if (inMs >= outMs) { inMs = 0; outMs = durationMs; }
                confirmed = true;
            }
            else if (key == 32) {
                if (audio.isPlaying()) audio.pause();
                else audio.playFrom(posMs, false);
            }
            else if (key == 2555904 || key == 'd' || key == 'D') {
                audio.playFrom(std::min(durationMs, posMs + 2000), false);
            }
            else if (key == 2424832 || key == 'a' || key == 'A') {
                audio.playFrom(std::max<long>(0, posMs - 2000), false);
            }
            else if (key == 'i' || key == 'I') {
                inMs = posMs;
            }
            else if (key == 'o' || key == 'O') {
                outMs = posMs;
            }
        }
        destroyWindow(audioWin);
        audio.stop();

        if (confirmed) {
            useAudio = true;
            audioStartMs = inMs;
            audioEndMs = outMs;
        }
    }
    else if (!audioPath.empty()) {
        cout << "Could not load audio file; continuing without audio." << endl;
    }

    // ---------- 6. Export: replay the recorded strokes at their real timing ----------
    cout << "\nRendering final video..." << endl;

    background.reset();
    DrawingCanvas exportCanvas(CANVAS_WIDTH, CANVAS_HEIGHT);
    exportCanvas.setBrushColor(canvas.getBrushColor());
    exportCanvas.setBrushThickness(canvas.getBrushThickness());
    ParticleSystem exportParticles;

    const string tempVideoPath = "temp_video.mp4";
    VideoRecorder recorder;
    if (!recorder.begin(tempVideoPath, RECORD_FPS, Size(CANVAS_WIDTH, CANVAS_HEIGHT))) {
        cerr << "Error: could not start video export." << endl;
        return -1;
    }

    const auto sourceStrokes = compressInterStrokeGaps(strokeLog.getStrokes(), MAX_INTER_STROKE_GAP_MS);
    size_t strokeIdx = 0, pointIdx = 0;
    long lastTimestampMs = 0;
    for (const auto& stroke : sourceStrokes) {
        if (!stroke.empty()) lastTimestampMs = std::max(lastTimestampMs, stroke.back().timestampMs);
    }
    long totalMs = lastTimestampMs + TAIL_HOLD_MS;
    double frameIntervalMs = 1000.0 / RECORD_FPS;

    for (double t = 0; t <= totalMs; t += frameIntervalMs) {
        // Feed any raw points whose timestamp has arrived into the export canvas
        while (strokeIdx < sourceStrokes.size()) {
            const auto& stroke = sourceStrokes[strokeIdx];
            bool strokeDone = true;
            while (pointIdx < stroke.size()) {
                if (stroke[pointIdx].timestampMs > t) { strokeDone = false; break; }
                exportCanvas.addPoint(stroke[pointIdx].pt);
                exportParticles.spawnBurst(stroke[pointIdx].pt, 3);
                pointIdx++;
            }
            if (!strokeDone) break; // wait for more time to pass before finishing this stroke
            exportCanvas.endStroke();
            strokeIdx++;
            pointIdx = 0;
        }

        exportParticles.update(static_cast<float>(frameIntervalMs / 1000.0));

        Mat exportFrame = background.hasBackground()
            ? background.getFrame(Size(CANVAS_WIDTH, CANVAS_HEIGHT))
            : Mat::zeros(CANVAS_HEIGHT, CANVAS_WIDTH, CV_8UC3);
        exportCanvas.draw(exportFrame);
        if (particlesEnabled) exportParticles.render(exportFrame);
        card.addFairytaleGreeting(exportFrame, greetingText, kPalettes[colorIndex].top, kPalettes[colorIndex].bottom);

        recorder.addFrame(exportFrame);
    }

    recorder.finalize();
    cout << "Export render complete." << endl;

    // ---------- 7. Mux audio ----------
    string renderedVideoPath = recorder.getOutputPath(); // may be .avi if VideoRecorder had to fall back
    string finalOutputPath = renderedVideoPath;
    if (useAudio) {
        string muxedPath = "birthday_video_final.mp4";
        if (VideoRecorder::muxAudio(renderedVideoPath, audioPath, audioStartMs, audioEndMs, muxedPath)) {
            finalOutputPath = muxedPath;
        }
    }

    cout << "\nDone! Your birthday video is at: " << finalOutputPath << endl;
    return 0;
}