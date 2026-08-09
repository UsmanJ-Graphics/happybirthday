# Finger-Writing Birthday Video Creator (V2)

Flow, in order:

1. **Import a background** — image or video, typed as a file path. Video opens an
   interactive trim window first.
2. **Record** — a clean window: just the background and your fingertip trace.
   No instructions, no HUD clutter, no text, no particles yet — just two small
   dots (recording indicator, finger-detected indicator). Stop whenever you're done.
3. **Edit** — a static preview window (camera is closed by this point) where you
   cycle fonts, toggle the sparkle effect, and edit the greeting text, all without
   needing to re-record.
4. **Audio** — pick a file, then trim exactly which part you want in an interactive
   preview window.
5. **Export** — replays your recorded stroke motion at the exact speed you wrote it,
   with your chosen font/particles baked in, into `temp_video.mp4`, then muxes in
   the trimmed audio to produce `birthday_video_final.mp4`.

## Why recording and rendering are separate passes

The writing capture step only logs your raw fingertip path with timestamps
(`StrokeRecorder`) — it does not render the final video. That happens once, in the
export step, after you've picked your font/particle/text settings. This means
changing your mind about the font or turning particles on/off never requires
you to re-record the writing.

## Hand tracking

Fingertip tracking uses the OpenCV Zoo MediaPipe hands pipeline — `MPPalmDet`
(palm detector) feeding `MPHandPose` (21-point hand landmark model), the same
engine as the standalone `finger_tracer` demo — instead of a YCrCb skin-color
heuristic. `HandTracker::isDetected()` is true specifically when the hand is
making a **pointing gesture** (index finger extended, the other three curled),
matching the app's "point to write, fold to lift the pen" interaction; an open
palm or any other hand shape lifts the pen just like no hand being visible.

This needs two `.onnx` files next to the executable:
`palm_detection_mediapipe_2023feb.onnx` and
`handpose_estimation_mediapipe_2023feb.onnx`. `CMakeLists.txt` copies them
there automatically after each build; if you're not using CMake, copy them
next to the binary by hand. If they're missing or fail to load, the program
prints an error and exits immediately at startup rather than failing silently
frame-by-frame.

There's no calibration step anymore — a trained model doesn't need trackbar
tuning the way the old skin-color threshold did.

## Important limitation: ffmpeg is required for audio

`cv::VideoWriter` (the only way OpenCV writes video) **cannot write audio streams at
all** — there's no pure-OpenCV way around this. After exporting a silent video, the
program shells out to the external `ffmpeg` command-line tool to mux in your trimmed
audio.

- Install ffmpeg and make sure `ffmpeg.exe` is on your PATH (`ffmpeg -version` should
  work from any terminal).
- If ffmpeg isn't found, the silent video is kept and the exact `ffmpeg` command to
  run yourself is printed — nothing fails silently.

## Controls

### Recording (step 3)
| Key | Action |
|---|---|
| Point index finger up | Draw |
| Fold finger / fist | Lift the pen |
| C | Clear |
| U | Undo last stroke |
| ENTER | Stop recording, move to editing |
| ESC | Cancel the whole run |

### Edit screen (step 4)
| Key | Action |
|---|---|
| F | Cycle text font |
| P | Toggle sparkle particle effect |
| T | Edit greeting text (typed in console) |
| ENTER | Continue to audio |
| ESC | Cancel |

### Video background trim window
| Key | Action |
|---|---|
| Left/Right (A/D) | Step one frame |
| `[` / `]` | Jump 10 frames |
| I / O | Set in / out point |
| ENTER | Confirm trim |
| ESC | Use full clip |

### Audio trim window
| Key | Action |
|---|---|
| SPACE | Play / pause |
| Left/Right (A/D) | Seek 2 seconds |
| I / O | Set in / out point |
| ENTER | Confirm and render |
| ESC | Skip audio (silent video) |

## Build (CMake)

```
mkdir build
cd build
cmake .. -G "MinGW Makefiles"
cmake --build .
```

Requires OpenCV with the **dnn** module (used by the hand-tracking pipeline), built
against a version that can load these 2023-vintage ONNX models (3-input `Clip` op —
OpenCV 4.7+; see the note under "Hand tracking" if you hit an import error on an
older OpenCV package). The `.onnx` model files are copied next to the built
executable automatically as a post-build step.

## Build (Code::Blocks / MinGW, no CMake)

1. Add every `.cpp` file in this folder to a new Code::Blocks project — this
   includes `MPPalmDet.cpp` and `mp_handpose.cpp` (the hand-tracking engine),
   not just the app's own files.
2. Compiler search directories → your OpenCV `include` path.
3. Linker search directories → your OpenCV `lib` path.
4. Linker settings → add `opencv_world4110` (or your version) and `winmm`.
5. Copy `palm_detection_mediapipe_2023feb.onnx` and
   `handpose_estimation_mediapipe_2023feb.onnx` next to the built `.exe`
   (CMake does this automatically; a manual project has to do it by hand).
6. Build and run. Have `ffmpeg.exe` on PATH before running if you want audio.

## Known limitations (stated up front, not hidden)

- **Video backgrounds load fully into memory** for free scrubbing, capped at ~1800
  frames (~60s at 30fps); longer source clips are truncated with a warning.
- **Particle "fading" is an approximation** — OpenCV has no per-shape alpha blending,
  so sparkles fade by dimming toward black rather than true transparency.
- **Audio muxing needs ffmpeg**, as explained above.
- **Hand tracking needs the two `.onnx` model files** next to the executable (see
  "Hand tracking" above); if they're missing, startup fails immediately with a
  clear error instead of running with broken detection.
- **File paths are typed into the console**, not picked via a graphical file dialog —
  OpenCV has no native file picker without pulling in a full GUI toolkit.
