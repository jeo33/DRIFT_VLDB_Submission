# @lint-ignore-every LICENSELINT
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from CMake's FindBLAS module.
# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.


include(CheckFunctionExists)
include(CMakePushCheckState)
include(FindPackageHandleStandardArgs)
cmake_push_check_state()
set(CMAKE_REQUIRED_QUIET ${BLAS_FIND_QUIETLY})


set(_blas_ORIG_CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES})
if(BLA_STATIC)
  if(WIN32)
    set(CMAKE_FIND_LIBRARY_SUFFIXES .lib ${CMAKE_FIND_LIBRARY_SUFFIXES})
  else()
    set(CMAKE_FIND_LIBRARY_SUFFIXES .a ${CMAKE_FIND_LIBRARY_SUFFIXES})
  endif()
else()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES} .so.3gf)
  endif()
endif()

macro(CHECK_BLAS_LIBRARIES LIBRARIES _prefix _name _flags _list _threadlibs _addlibdir _subdirs)


  set(_libraries_work TRUE)
  set(${LIBRARIES})
  set(_combined_name)

  set(_extaddlibdir "${_addlibdir}")
  if(WIN32)
    list(APPEND _extaddlibdir ENV LIB)
  elseif(APPLE)
    list(APPEND _extaddlibdir ENV DYLD_LIBRARY_PATH)
  else()
    list(APPEND _extaddlibdir ENV LD_LIBRARY_PATH)
  endif()
  list(APPEND _extaddlibdir "${CMAKE_C_IMPLICIT_LINK_DIRECTORIES}")

  foreach(_library ${_list})
    if(_library MATCHES "^-Wl,--(start|end)-group$")
      set(${LIBRARIES} ${${LIBRARIES}} "${_library}")
    else()
      set(_combined_name ${_combined_name}_${_library})
      if(NOT "${_threadlibs}" STREQUAL "")
        set(_combined_name ${_combined_name}_threadlibs)
      endif()
      if(_libraries_work)
        find_library(${_prefix}_${_library}_LIBRARY
          NAMES ${_library}
          PATHS ${_extaddlibdir}
          PATH_SUFFIXES ${_subdirs}
        )
        mark_as_advanced(${_prefix}_${_library}_LIBRARY)
        set(${LIBRARIES} ${${LIBRARIES}} ${${_prefix}_${_library}_LIBRARY})
        set(_libraries_work ${${_prefix}_${_library}_LIBRARY})
      endif()
    endif()
  endforeach()

  if(_libraries_work)
    set(CMAKE_REQUIRED_LIBRARIES ${_flags} ${${LIBRARIES}} ${_threadlibs})
    if(CMAKE_Fortran_COMPILER_LOADED)
      check_fortran_function_exists("${_name}" ${_prefix}${_combined_name}_WORKS)
    else()
      check_function_exists("${_name}_" ${_prefix}${_combined_name}_WORKS)
    endif()
    set(CMAKE_REQUIRED_LIBRARIES)
    set(_libraries_work ${${_prefix}${_combined_name}_WORKS})
  endif()

  if(_libraries_work)
    if("${_list}" STREQUAL "")
      set(${LIBRARIES} "${LIBRARIES}-PLACEHOLDER-FOR-EMPTY-LIBRARIES")
    else()
      set(${LIBRARIES} ${${LIBRARIES}} ${_threadlibs})
    endif()
  else()
    set(${LIBRARIES} FALSE)
  endif()
endmacro()

set(MKL_LIBRARIES)
if(NOT $ENV{BLA_VENDOR} STREQUAL "")
  set(BLA_VENDOR $ENV{BLA_VENDOR})
else()
  if(NOT BLA_VENDOR)
    set(BLA_VENDOR "All")
  endif()
endif()
if(BLA_VENDOR_THREADING)
  set(BLAS_mkl_THREADING ${BLA_VENDOR_THREADING})
else()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(BLAS_mkl_THREADING "gnu")
  else()
    set(BLAS_mkl_THREADING "intel")
  endif()
endif()

if(CMAKE_C_COMPILER_LOADED OR CMAKE_CXX_COMPILER_LOADED)
  if(WIN32)
    if(BLA_STATIC)
      set(BLAS_mkl_DLL_SUFFIX "")
    else()
      set(BLAS_mkl_DLL_SUFFIX "_dll")
    endif()
  else()
    if(BLA_STATIC)
      set(BLAS_mkl_START_GROUP "-Wl,--start-group")
      set(BLAS_mkl_END_GROUP "-Wl,--end-group")
    else()
      set(BLAS_mkl_START_GROUP "")
      set(BLAS_mkl_END_GROUP "")
    endif()
    if(BLAS_mkl_THREADING STREQUAL "gnu")
      set(BLAS_mkl_OMP "gomp")
    else()
      set(BLAS_mkl_OMP "iomp5")
    endif()
    set(BLAS_mkl_LM "-lm")
    set(BLAS_mkl_LDL "-ldl")
  endif()

  if(BLAS_FIND_QUIETLY OR NOT BLAS_FIND_REQUIRED)
    find_package(Threads)
  else()
    find_package(Threads REQUIRED)
  endif()

  set(BLAS_mkl_INTFACE "intel")
  if(BLA_VENDOR MATCHES "_64ilp")
    set(BLAS_mkl_ILP_MODE "ilp64")
  else()
    set(BLAS_mkl_ILP_MODE "lp64")
  endif()

  set(BLAS_SEARCH_LIBS "")

  set(BLAS_mkl_SEARCH_SYMBOL sgemm)
  set(_LIBRARIES MKL_LIBRARIES)
  if(WIN32)
    set(BLAS_SEARCH_LIBS_WIN_MAIN "")
    if(BLA_VENDOR STREQUAL "Intel10_32" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS_WIN_MAIN
        "mkl_intel_c${BLAS_mkl_DLL_SUFFIX}")
    endif()
    if(BLA_VENDOR MATCHES "^Intel10_64i?lp" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS_WIN_MAIN
        "mkl_intel_${BLAS_mkl_ILP_MODE}${BLAS_mkl_DLL_SUFFIX}")
    endif()

    set(BLAS_SEARCH_LIBS_WIN_THREAD "")
    if(BLA_VENDOR MATCHES "^Intel10_64i?lp$" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS_WIN_THREAD
        "libguide40 mkl_intel_thread${BLAS_mkl_DLL_SUFFIX}")
      list(APPEND BLAS_SEARCH_LIBS_WIN_THREAD
        "libiomp5md mkl_intel_thread${BLAS_mkl_DLL_SUFFIX}")
    endif()
    if(BLA_VENDOR MATCHES "^Intel10_64i?lp_seq$" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS_WIN_THREAD
        "mkl_sequential${BLAS_mkl_DLL_SUFFIX}")
    endif()

    foreach(MAIN ${BLAS_SEARCH_LIBS_WIN_MAIN})
      foreach(THREAD ${BLAS_SEARCH_LIBS_WIN_THREAD})
        list(APPEND BLAS_SEARCH_LIBS
          "${MAIN} ${THREAD} mkl_core${BLAS_mkl_DLL_SUFFIX}")
      endforeach()
    endforeach()
  else()
    if(BLA_VENDOR STREQUAL "Intel10_32" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS
        "mkl_${BLAS_mkl_INTFACE} mkl_${BLAS_mkl_THREADING}_thread mkl_core guide")

      list(APPEND BLAS_SEARCH_LIBS
        "${BLAS_mkl_START_GROUP} mkl_${BLAS_mkl_INTFACE} mkl_${BLAS_mkl_THREADING}_thread mkl_core ${BLAS_mkl_END_GROUP} ${BLAS_mkl_OMP}")
    endif()
    if(BLA_VENDOR MATCHES "^Intel10_64i?lp$" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS
        "mkl_${BLAS_mkl_INTFACE}_${BLAS_mkl_ILP_MODE} mkl_${BLAS_mkl_THREADING}_thread mkl_core guide")

      list(APPEND BLAS_SEARCH_LIBS
        "${BLAS_mkl_START_GROUP} mkl_${BLAS_mkl_INTFACE}_${BLAS_mkl_ILP_MODE} mkl_${BLAS_mkl_THREADING}_thread mkl_core ${BLAS_mkl_END_GROUP} ${BLAS_mkl_OMP}")
    endif()
    if(BLA_VENDOR MATCHES "^Intel10_64i?lp_seq$" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS
        "${BLAS_mkl_START_GROUP} mkl_${BLAS_mkl_INTFACE}_${BLAS_mkl_ILP_MODE} mkl_sequential mkl_core ${BLAS_mkl_END_GROUP}")
    endif()

    if(BLA_VENDOR STREQUAL "Intel" OR BLA_VENDOR STREQUAL "All")
      list(APPEND BLAS_SEARCH_LIBS
        "mkl")
      list(APPEND BLAS_SEARCH_LIBS
        "mkl_ia32")
      list(APPEND BLAS_SEARCH_LIBS
        "mkl_em64t")
    endif()
  endif()

  if(BLA_VENDOR MATCHES "^Intel10_64_dyn$" OR BLA_VENDOR STREQUAL "All")
    list(APPEND BLAS_SEARCH_LIBS
      "mkl_rt")
  endif()

  if(BLA_VENDOR STREQUAL "Intel10_32")
    set(BLAS_mkl_ARCH_NAME "ia32")
  else()
    set(BLAS_mkl_ARCH_NAME "intel64")
  endif()
  if(WIN32)
    set(BLAS_mkl_OS_NAME "win")
  elseif(APPLE)
    set(BLAS_mkl_OS_NAME "mac")
  else()
    set(BLAS_mkl_OS_NAME "lin")
  endif()
  if(DEFINED ENV{MKLROOT})
    file(TO_CMAKE_PATH "$ENV{MKLROOT}" BLAS_mkl_MKLROOT)
    get_filename_component(BLAS_mkl_MKLROOT_LAST_DIR "${BLAS_mkl_MKLROOT}" NAME)
    if(BLAS_mkl_MKLROOT_LAST_DIR STREQUAL "mkl")
      get_filename_component(BLAS_mkl_MKLROOT "${BLAS_mkl_MKLROOT}" DIRECTORY)
    endif()
  endif()
  set(BLAS_mkl_LIB_PATH_SUFFIXES
    "compiler/lib" "compiler/lib/${BLAS_mkl_ARCH_NAME}_${BLAS_mkl_OS_NAME}"
    "mkl/lib" "mkl/lib/${BLAS_mkl_ARCH_NAME}_${BLAS_mkl_OS_NAME}"
    "lib/${BLAS_mkl_ARCH_NAME}_${BLAS_mkl_OS_NAME}")

  foreach(IT ${BLAS_SEARCH_LIBS})
    string(REPLACE " " ";" SEARCH_LIBS ${IT})
    if(NOT ${_LIBRARIES})
      check_blas_libraries(
        ${_LIBRARIES}
        BLAS
        ${BLAS_mkl_SEARCH_SYMBOL}
        ""
        "${SEARCH_LIBS}"
        "${CMAKE_THREAD_LIBS_INIT};${BLAS_mkl_LM};${BLAS_mkl_LDL}"
        "${BLAS_mkl_MKLROOT}"
        "${BLAS_mkl_LIB_PATH_SUFFIXES}"
        )
    endif()
  endforeach()

  unset(BLAS_mkl_ILP_MODE)
  unset(BLAS_mkl_INTFACE)
  unset(BLAS_mkl_THREADING)
  unset(BLAS_mkl_OMP)
  unset(BLAS_mkl_DLL_SUFFIX)
  unset(BLAS_mkl_LM)
  unset(BLAS_mkl_LDL)
  unset(BLAS_mkl_MKLROOT)
  unset(BLAS_mkl_MKLROOT_LAST_DIR)
  unset(BLAS_mkl_ARCH_NAME)
  unset(BLAS_mkl_OS_NAME)
  unset(BLAS_mkl_LIB_PATH_SUFFIXES)
endif()


find_package_handle_standard_args(MKL REQUIRED_VARS MKL_LIBRARIES)

cmake_pop_check_state()
set(CMAKE_FIND_LIBRARY_SUFFIXES ${_blas_ORIG_CMAKE_FIND_LIBRARY_SUFFIXES})
