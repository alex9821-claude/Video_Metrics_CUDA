# Video Metrics CUDA - cross-platform build (Windows with Visual Studio + CUDA toolkit, Linux, MinGW).
#
#   Windows ("x64 Native Tools Command Prompt for VS", so that nvcc finds cl.exe):
#     cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 ^
#           -DVMAF_ROOT=%CD%\libvmaf-install
#     cmake --build build
#     ctest --test-dir build -C Release --output-on-failure
#
#   Options:
#     -DCMAKE_CUDA_ARCHITECTURES=86   GPU architecture(s); default "native" (CMake 3.24+, needs the GPU present)
#     -DVMAF_ROOT=<dir>               libvmaf install prefix (include/libvmaf, lib, bin); enables the vmaf metric
#     -DVMC_CPU_ONLY=ON               no CUDA at all: CPU implementations only (run with --cpu)
#
#   Produces: cuda_metrics(.exe) and the shared library videometrics_cuda (.dll / lib*.so) for python/.
cmake_minimum_required(VERSION 3.18)
project(VideoMetricsCUDA LANGUAGES CXX)

option(VMC_CPU_ONLY "Build without CUDA (CPU implementations only)" OFF)
option(VMC_STATIC_RUNTIME "Link the C++ runtime statically (MinGW builds)" OFF)
set(VMAF_ROOT "" CACHE PATH "Install prefix of Netflix libvmaf (enables the vmaf metric)")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- CUDA -------------------------------------------------------------------------------------------------
if(NOT VMC_CPU_ONLY)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA compiler (nvcc) not found. Install the CUDA toolkit and make sure nvcc and the host "
                        "compiler are available (on Windows: run from the 'x64 Native Tools Command Prompt for VS'), "
                        "or configure with -DVMC_CPU_ONLY=ON.")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 86)
    endif()
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 14)
endif()

# ---- libvmaf (optional) -----------------------------------------------------------------------------------
set(VMC_HAVE_VMAF OFF)
set(VMC_VMAF_CUDA OFF)
if(NOT VMAF_ROOT AND EXISTS "${CMAKE_SOURCE_DIR}/libvmaf-install")
  set(VMAF_ROOT "${CMAKE_SOURCE_DIR}/libvmaf-install")
endif()
if(VMAF_ROOT)
  find_path(VMAF_INCLUDE_DIR libvmaf/libvmaf.h HINTS "${VMAF_ROOT}/include" NO_DEFAULT_PATH)
  find_library(VMAF_LIBRARY NAMES vmaf libvmaf HINTS "${VMAF_ROOT}/lib" "${VMAF_ROOT}/lib64" "${VMAF_ROOT}/bin"
               PATH_SUFFIXES x86_64-linux-gnu aarch64-linux-gnu NO_DEFAULT_PATH)
  if(VMAF_INCLUDE_DIR AND VMAF_LIBRARY)
    set(VMC_HAVE_VMAF ON)
    if(EXISTS "${VMAF_INCLUDE_DIR}/libvmaf/libvmaf_cuda.h")
      set(VMC_VMAF_CUDA ON)
    endif()
    message(STATUS "libvmaf: ${VMAF_LIBRARY} (CUDA backend: ${VMC_VMAF_CUDA})")
  else()
    message(WARNING "VMAF_ROOT=${VMAF_ROOT} has no libvmaf; building without the vmaf metric")
  endif()
else()
  message(STATUS "libvmaf not given (-DVMAF_ROOT=...): building without the vmaf metric")
endif()

# ---- common settings ------------------------------------------------------------------------------------------
set(CORE_SOURCES src/psnr.cu src/ssim.cu src/vmaf.cpp)
set(HEADERS src/common.h src/reduce.cuh)

if(VMC_CPU_ONLY)
  # the .cu files hold plain C++ next to the CUDA code; with CPU_ONLY only the C++ is compiled
  # (compilers do not know the .cu extension: tell them it is C++)
  if(MSVC)
    set(_force_cxx "/TP")
  else()
    set(_force_cxx "-x c++")
  endif()
  set_source_files_properties(src/main.cu src/psnr.cu src/ssim.cu PROPERTIES LANGUAGE CXX COMPILE_FLAGS "${_force_cxx}")
else()
  set_source_files_properties(src/main.cu src/psnr.cu src/ssim.cu PROPERTIES LANGUAGE CUDA)
endif()

function(vmc_configure target)
  target_include_directories(${target} PRIVATE src)
  if(VMC_CPU_ONLY)
    target_compile_definitions(${target} PRIVATE CPU_ONLY)
  endif()
  if(VMC_HAVE_VMAF)
    target_compile_definitions(${target} PRIVATE WITH_VMAF)
    target_include_directories(${target} PRIVATE "${VMAF_INCLUDE_DIR}" "${VMAF_INCLUDE_DIR}/libvmaf")
    if(VMC_VMAF_CUDA)
      target_compile_definitions(${target} PRIVATE HAVE_CUDA)
    endif()
  endif()
  if(MSVC)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
  endif()
  if(NOT VMC_CPU_ONLY)
    set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  endif()
endfunction()

# The metrics are compiled twice: for the program (fatal errors exit) and for the library
# (-DVMC_LIBRARY: fatal errors become exceptions the C API reports as error codes).
add_library(vmc_core_app OBJECT ${CORE_SOURCES} ${HEADERS})
vmc_configure(vmc_core_app)

add_library(vmc_core_lib OBJECT ${CORE_SOURCES} ${HEADERS})
vmc_configure(vmc_core_lib)
target_compile_definitions(vmc_core_lib PRIVATE VMC_LIBRARY)
set_target_properties(vmc_core_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

function(vmc_link target)
  if(VMC_HAVE_VMAF)
    target_link_libraries(${target} PRIVATE "${VMAF_LIBRARY}")
    if(NOT WIN32)
      find_package(Threads REQUIRED)
      target_link_libraries(${target} PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m)
    endif()
  endif()
  if(VMC_STATIC_RUNTIME AND MINGW)
    target_link_options(${target} PRIVATE -static)
  endif()
endfunction()

# ---- cuda_metrics -------------------------------------------------------------------------------------------------
add_executable(cuda_metrics src/main.cu)
vmc_configure(cuda_metrics)
target_link_libraries(cuda_metrics PRIVATE vmc_core_app)
vmc_link(cuda_metrics)

# ---- shared library for the Python wrapper (src/capi.cpp) ---------------------------------------------------------------
add_library(videometrics_cuda SHARED src/capi.cpp)
vmc_configure(videometrics_cuda)
target_compile_definitions(videometrics_cuda PRIVATE VMC_LIBRARY)
target_link_libraries(videometrics_cuda PRIVATE vmc_core_lib)
vmc_link(videometrics_cuda)
# lib/libvideometrics_cuda.so on Linux, videometrics_cuda.dll on Windows (what python/ looks for)
set_target_properties(videometrics_cuda PROPERTIES OUTPUT_NAME videometrics_cuda POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  set_target_properties(videometrics_cuda PROPERTIES PREFIX "")
endif()

# libvmaf as a DLL must sit next to the binaries to be found at run time
if(WIN32 AND VMC_HAVE_VMAF)
  get_filename_component(_vmaf_dir "${VMAF_LIBRARY}" DIRECTORY)
  file(GLOB _vmaf_dlls "${VMAF_ROOT}/bin/*vmaf*.dll" "${_vmaf_dir}/*vmaf*.dll")
  foreach(_dll ${_vmaf_dlls})
    add_custom_command(TARGET cuda_metrics POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:cuda_metrics>")
  endforeach()
endif()

# ---- tests (ctest) ------------------------------------------------------------------------------------------------------
enable_testing()
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME selftest
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/selftest.py --binary $<TARGET_FILE:cuda_metrics>)
  add_test(NAME python_wrapper
           COMMAND ${Python3_EXECUTABLE} -m unittest discover -v tests
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python)
  set_tests_properties(python_wrapper PROPERTIES
           ENVIRONMENT "VIDEO_METRICS_CUDA_LIB=$<TARGET_FILE:videometrics_cuda>")
endif()

install(TARGETS cuda_metrics videometrics_cuda RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
