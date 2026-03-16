cmake_minimum_required(VERSION 3.14)
project(DNN_Scratch)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "-O3 -march=native") # Optimize math deeply

include(FetchContent)
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG        3.4.0
)
FetchContent_MakeAvailable(eigen)

add_executable(dnn_mnist 
    src/main.cpp 
    src/NeuralNetwork.cpp
)
target_link_libraries(dnn_mnist PRIVATE Eigen3::Eigen)
target_include_directories(dnn_mnist PRIVATE src)
