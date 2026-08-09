cmake_minimum_required(VERSION 3.10)
project(finger_tracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio dnn)

add_executable(finger_tracer
    finger_tracer.cpp
    MPPalmDet.cpp
    mp_handpose.cpp
)

target_include_directories(finger_tracer PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(finger_tracer PRIVATE ${OpenCV_LIBS})
