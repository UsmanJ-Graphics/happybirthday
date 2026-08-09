cmake_minimum_required(VERSION 3.10)
project(birthday_card_creator LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR
    "AudioManager.cpp uses the Windows MCI API (windows.h / mmsystem.h / winmm.lib) "
    "directly, so this project only builds on Windows as-is. Porting audio to "
    "something cross-platform (e.g. miniaudio, SDL2_mixer) would be a separate change.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio dnn)

add_executable(birthday_card_creator
    main.cpp
    AudioManager.cpp
    Backgroundsource.cpp
    BirthdayCard.cpp
    DrawingCanvas.cpp
    HandTracker.cpp
    Particlesystem.cpp
    StrokeRecorder.cpp
    Videorecorder.cpp
    # MediaPipe hand-tracking engine (ported from the finger_tracer demo)
    MPPalmDet.cpp
    mp_handpose.cpp
)

target_include_directories(birthday_card_creator PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(birthday_card_creator PRIVATE ${OpenCV_LIBS} winmm)

# Copy the ONNX models next to the built executable so HandTracker's default
# relative paths ("palm_detection_mediapipe_2023feb.onnx", etc.) resolve
# without the user having to pass explicit paths or copy files by hand.
add_custom_command(TARGET birthday_card_creator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/palm_detection_mediapipe_2023feb.onnx"
        "${CMAKE_CURRENT_SOURCE_DIR}/handpose_estimation_mediapipe_2023feb.onnx"
        "$<TARGET_FILE_DIR:birthday_card_creator>"
)
