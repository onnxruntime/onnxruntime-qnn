#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# Build the shared CustomOp fixture target without configuring ORT.
REPO_ROOT=$(git rev-parse --show-toplevel)
source "${REPO_ROOT}/qcom/scripts/linux/tools.sh"
set_strict_mode

config=${1:-Release}
case "${config}" in
  Debug|Release|RelWithDebInfo) ;;
  *) die "Unsupported CustomOp build configuration: ${config}" ;;
esac
sdk=${2:-$(get_qairt_contentdir)}
sdk=$(realpath -- "${sdk}")
build_root="${REPO_ROOT}/build/custom-op-packages"
build="${build_root}/${config}"
identity="${build_root}/qairt-sdk-identity-${config}.json"
identity_tool="${REPO_ROOT}/qcom/scripts/all/qairt_sdk_identity.py"

cmake="$(get_cmake_bindir)/cmake"
ninja="$(get_ninja_bindir)/ninja"
export ORT_BUILD_TOOLS_PATH="$(get_tools_dir)"
get_llvm_contentdir > /dev/null
get_hexagon_sdk_contentdir > /dev/null

# A changed SDK must rebuild libraries even when generator inputs are unchanged.
if ! python "${identity_tool}" --sdk "${sdk}" --check-build "${build}" > /dev/null 2>&1; then
  rm -rf -- "${build}"
fi
mkdir -p "${build_root}"
rm -f -- "${identity}"
"${cmake}" -S "${REPO_ROOT}/cmake/qnn_custom_op" -B "${build}" -G Ninja \
  "-DCMAKE_MAKE_PROGRAM=${ninja}" "-DCMAKE_BUILD_TYPE=${config}" \
  "-Donnxruntime_QNN_HOME=${sdk}" \
  "-Donnxruntime_QNN_UDO_GENERATOR_PYTHON:FILEPATH=$(command -v python)"
"${cmake}" --build "${build}" --target QnnUDO_MyAdd_HTP --parallel
python "${identity_tool}" --sdk "${sdk}" --output "${identity}"
python "${REPO_ROOT}/qcom/scripts/all/custom_op/prepare_custom_op.py" --build "${build}" --qairt-sdk "${sdk}"
