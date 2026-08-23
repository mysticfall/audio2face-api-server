cmake_minimum_required(VERSION 3.24)

project(audio2face-api-server LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(A2X_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Path to Audio2Face-3D-SDK root")
set(A2X_BUILD_TYPE "release" CACHE STRING "Audio2X build type directory")
set(
    A2X_LIB_PATH
    "${A2X_ROOT}/_build/${A2X_BUILD_TYPE}/audio2x-sdk/lib/libaudio2x.so"
    CACHE FILEPATH
    "Path to libaudio2x shared library"
)

add_executable(audio2face-api-server
    src/diagnostics.cpp
    src/main.cpp
    src/transport.cpp
)

target_include_directories(audio2face-api-server SYSTEM PRIVATE
    "${A2X_ROOT}/audio2face-sdk/include"
    "${A2X_ROOT}/audio2emotion-sdk/include"
    "${A2X_ROOT}/audio2x-common/include"
)

target_link_libraries(audio2face-api-server PRIVATE
    "${A2X_LIB_PATH}"
)

target_link_libraries(audio2face-api-server PRIVATE pthread)

target_compile_options(audio2face-api-server PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

set_target_properties(audio2face-api-server PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

if(BUILD_TESTING)
    add_executable(audio2face-transport-tests
        src/transport.cpp
        tests/transport_tests.cpp
    )

    target_include_directories(audio2face-transport-tests PRIVATE src)

    target_compile_options(audio2face-transport-tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    add_test(NAME audio2face-transport-tests COMMAND audio2face-transport-tests)

    add_executable(audio2face-diagnostics-tests
        src/diagnostics.cpp
        tests/diagnostics_tests.cpp
    )

    target_include_directories(audio2face-diagnostics-tests PRIVATE src)

    target_compile_options(audio2face-diagnostics-tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    add_test(NAME audio2face-diagnostics-tests COMMAND audio2face-diagnostics-tests)
endif()
