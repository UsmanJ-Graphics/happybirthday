<p align="center"><img src="assets/banner.svg" alt="Finger Tracer — Air-Drawn Birthday Card" width="100%"></p>

# Finger Tracer — Air-Drawn Birthday Card

**Draw a birthday card in the air with your finger: webcam hand tracking, particles, sound, and video export.**

![C++](https://img.shields.io/badge/C%2B%2B-informational?style=flat-square) ![OpenCV](https://img.shields.io/badge/OpenCV-informational?style=flat-square) ![MediaPipe](https://img.shields.io/badge/MediaPipe-informational?style=flat-square) ![ONNX](https://img.shields.io/badge/ONNX-informational?style=flat-square) ![CMake](https://img.shields.io/badge/CMake-informational?style=flat-square)

## Overview

Finger Tracer uses a webcam and MediaPipe hand-pose models (ONNX) to track your fingertip in real time, letting you draw strokes in the air on a digital canvas. The finished drawing becomes an animated birthday card with particle effects and audio, and can be exported as a video replay of your strokes.

## Features

- **Real-time hand tracking** — MediaPipe palm detection + hand-pose estimation via ONNX models (`HandTracker`, `MPPalmDet`, `MPHandPose`).
- **Air drawing canvas** — stroke recording with pen-lift detection when the finger curls (`DrawingCanvas`, `StrokeRecorder`).
- **Birthday card rendering** with a particle system (`BirthdayCard`, `ParticleSystem`).
- **Audio feedback** (`AudioManager`) and background source compositing (`Backgroundsource`).
- **Video export** — replays strokes with realistic timing, compressing long tracking pauses, and holds the finished card at the end (`VideoRecorder`).

## Demo preview

![Demo preview](assets/demo.svg)

*Animated preview illustrating the project's visuals (not a screen capture). Replace with a real capture when available.*

## Tech stack

- C++
- OpenCV
- MediaPipe
- ONNX
- CMake

## Build & run

Windows + Visual Studio: open `fingertracer.slnx`, or configure with CMake using `fingertracer/src/CMakeLists.txt`. Requires OpenCV and a webcam; ONNX models are included in `fingertracer/src/`.

## Project structure

```text
fingertracer/src/   tracker, canvas, card, particles, audio, recorder
dependencies/       vendored libraries
```

## Status

Working creative-coding project. Animated demo preview is an illustrative preview of the air-drawing concept.

---

Built by [Usman Javed](https://github.com/UsmanJ-Graphics) · Graphics programmer & systems developer
