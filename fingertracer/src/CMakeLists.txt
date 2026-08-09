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

# Copy OpenCV's video I/O plugin DLLs (FFMPEG, Media Foundation) next to the
# built executable. These are separate loadable plugins, NOT part of
# opencv_world*.dll, so without this step cv::VideoCapture/cv::VideoWriter
# silently fail to open ANY video file even though find_package(OpenCV)
# succeeded and everything else about the app runs fine. This is exactly the
# gap that causes "can't import video" while photo import works perfectly.
#
# If auto-detection below picks the wrong folder for your OpenCV install,
# override it: cmake -DOPENCV_VIDEOIO_PLUGIN_DIR="C:/path/to/opencv/build/x64/vc16/bin" ..
if(WIN32)
  set(OPENCV_VIDEOIO_PLUGIN_DIR "" CACHE PATH
      "Folder containing opencv_videoio_ffmpeg*.dll / opencv_videoio_msmf*.dll (e.g. <opencv>/build/x64/vc16/bin). Auto-detected from OpenCV_DIR if left blank.")

  if(OPENCV_VIDEOIO_PLUGIN_DIR STREQUAL "")
    # OpenCV_DIR is usually .../build or .../build/x64/vc16/lib; the plugin
    # DLLs live in the matching bin/ folder right next to it.
    get_filename_component(_ocv_dir_parent "${OpenCV_DIR}" DIRECTORY)
    if(EXISTS "${OpenCV_DIR}/bin")
      set(OPENCV_VIDEOIO_PLUGIN_DIR "${OpenCV_DIR}/bin")
    elseif(EXISTS "${_ocv_dir_parent}/bin")
      set(OPENCV_VIDEOIO_PLUGIN_DIR "${_ocv_dir_parent}/bin")
    endif()
  endif()

  file(GLOB _ocv_videoio_plugins
      "${OPENCV_VIDEOIO_PLUGIN_DIR}/opencv_videoio_ffmpeg*.dll"
      "${OPENCV_VIDEOIO_PLUGIN_DIR}/opencv_videoio_msmf*.dll")

  if(_ocv_videoio_plugins)
    add_custom_command(TARGET birthday_card_creator POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_ocv_videoio_plugins}
            "$<TARGET_FILE_DIR:birthday_card_creator>"
        COMMENT "Copying OpenCV video I/O plugin DLLs next to the executable")
  else()
    message(WARNING
        "Could not find opencv_videoio_ffmpeg*.dll / opencv_videoio_msmf*.dll under "
        "'${OPENCV_VIDEOIO_PLUGIN_DIR}'. cv::VideoCapture/cv::VideoWriter will fail at "
        "runtime (video import/export) until these are copied next to the .exe by hand, "
        "or re-run CMake with -DOPENCV_VIDEOIO_PLUGIN_DIR=<correct path>.")
  endif()
endif()