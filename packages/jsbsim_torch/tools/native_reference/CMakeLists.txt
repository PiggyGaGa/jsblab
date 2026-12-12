cmake_minimum_required(VERSION 3.18)
project(jsbsim_torch_reference LANGUAGES C CXX)

if(NOT JSBSIM_SOURCE_DIR OR NOT REFERENCE_COMMIT OR NOT EXPORTER_SHA256)
  message(FATAL_ERROR "Use tools/export_reference.py to prepare the pinned source")
endif()
set(BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
set(BUILD_JULIA_PACKAGE OFF CACHE BOOL "" FORCE)
set(BUILD_MATLAB_SFUNCTION OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SYSTEM_EXPAT OFF CACHE BOOL "" FORCE)
set(CMAKE_DISABLE_FIND_PACKAGE_CxxTest TRUE CACHE BOOL "" FORCE)
add_subdirectory("${JSBSIM_SOURCE_DIR}" upstream EXCLUDE_FROM_ALL)

add_executable(jsbsim_native_reference export.cpp)
target_link_libraries(jsbsim_native_reference PRIVATE libJSBSim)
target_compile_features(jsbsim_native_reference PRIVATE cxx_std_17)
target_compile_definitions(jsbsim_native_reference PRIVATE
  REFERENCE_COMMIT="${REFERENCE_COMMIT}"
  EXPORTER_SHA256="${EXPORTER_SHA256}")
set_target_properties(jsbsim_native_reference PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin")
