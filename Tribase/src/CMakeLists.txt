include_directories(${CMAKE_CURRENT_SOURCE_DIR})

set(SRC_FILES
    Clustering.cpp
    Index.cpp
    IVF.cpp
)

add_library(Tribase STATIC ${SRC_FILES})

if(TRIBASE_PROFILE_TIME)
    target_compile_definitions(Tribase PUBLIC PROFILE_TIME)
endif()

target_link_libraries(Tribase PUBLIC OpenMP::OpenMP_CXX
                                    ${TRIBASE_BLAS_LIBS})

add_executable(main main.cpp)
target_link_libraries(main Tribase faiss)

add_executable(query query.cpp)
target_link_libraries(query Tribase faiss)

add_executable(uniform_dataset_generate uniform_dataset_generate.cpp)

if(TRIBASE_BUILD_TESTS)
    add_subdirectory(tests)
endif()