cmake_minimum_required(VERSION 3.1)
project(trim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CXX_FLAGS)
    set(CMAKE_CXX_FLAGS "-mavx2 -mfma -mf16c -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw -mpopcnt -O3 -fopenmp -fpic -DNDEBUG")
endif()

include_directories(${CMAKE_CURRENT_LIST_DIR}/include)
include_directories("/usr/include/hdf5/serial")


add_library(faiss_blas STATIC src/faiss_blas.cc)
add_library(faiss STATIC src/faiss.cc)

target_link_libraries(faiss faiss_blas)

file(GLOB examples ${CMAKE_CURRENT_LIST_DIR}/examples/*.cc)

foreach(path ${examples})
    get_filename_component(name ${path} NAME_WE)
    add_executable(${name} ${path})
    target_link_libraries(${name} faiss pthread)
endforeach()
