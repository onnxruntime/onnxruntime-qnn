# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)
project(QnnCustomOpPackages LANGUAGES NONE)

get_filename_component(_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(TEST_SRC_DIR "${_REPO_ROOT}/onnxruntime/test")
set(onnxruntime_target_platform "x86_64")
set(onnxruntime_QNN_BUILD_UDO_OP_PACKAGES ON CACHE BOOL "Build HTP Custom Op test packages")
include("${_REPO_ROOT}/cmake/onnxruntime_unittests_udo.cmake")
