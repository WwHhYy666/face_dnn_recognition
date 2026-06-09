cmake_minimum_required(VERSION 3.20)

project(FaceRecognitionOpenCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs objdetect dnn)

add_executable(FaceRecognition
    src/main.cpp
)

target_link_libraries(FaceRecognition PRIVATE ${OpenCV_LIBS})

if (WIN32)
    target_compile_definitions(FaceRecognition PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

if (MSVC)
    target_compile_options(FaceRecognition PRIVATE /W4 /permissive-)
else()
    target_compile_options(FaceRecognition PRIVATE -Wall -Wextra -pedantic)
endif()
