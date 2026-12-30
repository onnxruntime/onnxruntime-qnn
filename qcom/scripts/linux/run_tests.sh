#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

REPO_ROOT=$(git rev-parse --show-toplevel)

source "${REPO_ROOT}/qcom/scripts/linux/common.sh"
source "${REPO_ROOT}/qcom/scripts/linux/tools.sh"

set_strict_mode

# QNN CPU is not advertised by default; tests use it as the x86 attach point, so opt in.
export ORT_QNN_ENABLE_CPU_BACKEND=1

declare -i errors=0
#
# Run a command and increment ${errors} if it fails.
#
function count_errors() {
    set +e
    "$@"
    rc=$?
    set -e

    if [ ${rc} -ne 0 ]; then
        errors=$(($errors+1))
    fi
}

#
# Run a model test with onnxruntime_plugin_ep_onnx_test
#
function run_model_test() {
    local backend="${1}"
    local suite="${2}"
    local test_path="${3:-testdata/${suite}}"

    local model_log="${build_dir}/${suite}_model_tests.log"
    local model_xml="${build_dir}/${suite}_model_tests.results.xml"

    # Remove old log and XML files
    if [ -f "${model_log}" ]; then
        rm -f "${model_log}"
    fi
    if [ -f "${model_xml}" ]; then
        rm -f "${model_xml}"
    fi

    log_info "-=-=-=- Running onnx/models ${suite} tests with the ABI-stable EP plugin -=-=-=-"

    local runner_test_path="${test_path}"
    local filtered_test_root=""
    local filtered_test_path=""
    if [ "${suite}" = "node" ]; then
        # The upstream plugin runner takes a whole suite directory and has no
        # per-case skip flag. Filter QNN-owned exclusions into a temporary copy.
        # The filter requires a destination that does not yet exist. Keep the
        # temporary parent separate from the destination passed to the filter.
        filtered_test_root=$(mktemp -d -t qnn-model-tests.XXXXXX)
        filtered_test_path="${filtered_test_root}/${suite}"
        # Remove the temporary copy on either a normal return or an early
        # script exit (including a filter failure or interruption).
        trap 'if [ -n "${filtered_test_root}" ]; then rm -rf -- "${filtered_test_root}" || true; fi; trap - RETURN EXIT' RETURN EXIT
        set +e
        "${python_exe}" "${REPO_ROOT}/qcom/scripts/all/model_test_filter.py" \
            --source "${test_path}" \
            --destination "${filtered_test_path}" \
            --suite "${suite}" \
            --backend "${backend}" | tee "${model_log}"
        filter_return_code=${PIPESTATUS[0]}
        set -e
        if [ ${filter_return_code} -ne 0 ]; then
            errors=$(($errors+1))
            return
        fi
        runner_test_path="${filtered_test_path}"
    fi

    set +e
    "${build_dir}/onnxruntime_plugin_ep_onnx_test" \
        -j 1 \
        --plugin_ep_libs "qnn|libonnxruntime_providers_qnn.so" \
        --plugin_eps qnn \
        -i "backend_type|${backend}" \
        "${runner_test_path}" 2>&1 | tee -a "${model_log}"
    test_return_code=$?
    set -e
    if [ -n "${filtered_test_root}" ]; then
        rm -rf -- "${filtered_test_root}" || log_warn "Failed to remove filtered model-test suite: ${filtered_test_root}"
        filtered_test_root=""
        trap - RETURN EXIT
    fi

    if [ -f "${model_log}" ]; then
        "${python_exe}" "${REPO_ROOT}/qcom/scripts/all/model_test_log_to_junit_xml.py" \
            "${model_log}" > "${model_xml}"
    fi

    if [ ${test_return_code} -ne 0 ]; then
        errors=$(($errors+1))
    fi
}

python_exe=python3

for i in "$@"; do
  case $i in
    --python=*)
      python_exe="${i#*=}"
      shift
      ;;
    *)
      echo "Unknown argument: ${i}"
      exit 1
  esac
done

cd "$(dirname ${BASH_SOURCE[0]})"
build_dir="${PWD}"

onnx_models_root="$(get_onnx_models_dir)"

# CTestTestfile.cmake files aren't relocatable. Rewrite it to find the build in this directory.
orig_build_dir=$(sed -n "s@# Build directory: @@p" CTestTestfile.cmake)
sed --in-place=".bak" "s@${orig_build_dir}@${build_dir}@g" CTestTestfile.cmake

host_arch="$(uname -m)"
if [ "${host_arch}" == "aarch64" ]; then
    # Linux ARM64 has no snapshot golden producer or accuracy routing yet.
    sed --in-place=".bak" \
        '/onnxruntime_provider_test/s@--gtest_filter=-QnnAcc_\*@--gtest_filter=-QnnSnapshot_*@g' \
        CTestTestfile.cmake

    grep -q -- '--gtest_filter=-QnnSnapshot_\*' CTestTestfile.cmake ||
        { echo "ERROR: failed to apply Linux ARM64 provider-test filter"; exit 1; }
elif [ "${host_arch}" = "x86_64" ] &&
     [ -z "${QNN_UT_TWO_PASS_SNAPSHOT_ACCURACY:-}" ]; then
    # Normalize either filter left by a previous invocation of this runner.
    provider_filter='-QnnAcc_*'
    if [ "${QNN_UT_RUN_ACCURACY:-0}" = "1" ]; then
        provider_filter='*'
    fi
    provider_test_entry='^[[:space:]]*add_test\((onnxruntime_provider_test|\[=*\[onnxruntime_provider_test\]=*\])[[:space:]]'
    sed -E --in-place=".bak" \
        "/${provider_test_entry}/s@\"--gtest_filter=(-QnnAcc_\\*|\\*)\"@\"--gtest_filter=${provider_filter}\"@g" \
        CTestTestfile.cmake

    if [ "${provider_filter}" = "*" ]; then
        grep -Eq "${provider_test_entry}.*\"--gtest_filter=\\*\"" CTestTestfile.cmake ||
            { echo "ERROR: failed to include QNN Accuracy in provider tests"; exit 1; }
        log_info "Including QnnAcc_* in provider tests."
    fi
fi

if [[ "$(uname -m)" == "aarch64" ]]; then
    if [[ -n "${ORT_QNN_UDO_REQUIRED_HTP_ARCH:-}" ]]; then
        count_errors sh "${build_dir}/custom_op/run_custom_op_tests.sh"
    fi
elif [[ -f "${build_dir}/custom_op/run_custom_op_tests.sh" &&
        ( ! -f "${build_dir}/custom_op_policy.txt" ||
          "$(cat "${build_dir}/custom_op_policy.txt")" != OFF ) ]]; then
    count_errors sh "${build_dir}/custom_op/run_custom_op_tests.sh"
fi
if [ -n "${QNN_UT_TWO_PASS_SNAPSHOT_ACCURACY:-}" ]; then
    source "${REPO_ROOT}/qcom/scripts/linux/qnn_test_stages.sh"
    log_info "-=-=-=- Running provider baseline -=-=-=-"
    # This build registers only the provider test with CTest. Run its baseline
    # directly, leaving Snapshot and Accuracy to the dedicated two-pass runner.
    provider_report="${build_dir}/onnxruntime_provider_test.${BUILD_CONFIG_DIR:-$(basename "${build_dir}")}.results.xml"
    rm -f -- "${build_dir}/onnxruntime_provider_test.results.xml" "${provider_report}"
    count_errors qnn_run_provider "${build_dir}/onnxruntime_provider_test" "${build_dir}" \
        --gtest_filter="-${QNN_NON_ROUTED_EXCLUSIONS}" \
        --gtest_output="xml:${provider_report}"
else
    log_info "-=-=-=- Running ctests -=-=-=-"
    count_errors ./ctest --verbose --timeout "${QNN_PROVIDER_TIMEOUT_SECONDS:-10800}" --stop-on-failure
fi

# TODO: We will support python wheel in linux
# log_info "-=-=-=- Running Python tests -=-=-=-"
# mapfile -t PYTHON_TEST_FILES < "python_test_files.txt"

# for python_file in "${PYTHON_TEST_FILES[@]}"; do
#     if [ -f "${python_file}" ]; then
#         # TODO: [AISW-164203] ORT test failures on Rubik Pi
#         if [[ "${python_file}" =~ ^(onnxruntime_test_python(_compile_api|_mlops)?.py)$ ]]; then
#             log_warn "Skipping ${python_file} due to known failures."
#         else
#             log_debug "Running ${python_file}..."
#             count_errors "${python_exe}" ${python_file}
#         fi
#     else
#         log_warn "Failed to find ${python_file} - may be OK on platforms which do not support Python."
#     fi
# done

# if [ -d "quantization" ]; then
#     # Quantization tests ran calling unittest directly in MSFT build.py
#     count_errors "${python_exe}" -m unittest discover -s quantization
# else
#     log_warn "Failed to find directory 'quantization' - may be OK on platforms which do not support Python."
# fi

log_info "-=-=-=- Running ONNX model tests -=-=-=-"

cd "${onnx_models_root}"

declare -a model_test_runners=("run_model_test")
for runner in "${model_test_runners[@]}"; do

    # Following tests are not supported on ARM64 Linux Runner
    # TODO: [AISW-163150]
    if [ "$(uname -m)" == "aarch64" ]; then
        rm -rf "${REPO_ROOT}/cmake/external/onnx/onnx/backend/test/data/node/test_strnormalizer_export_monday_casesensintive_lower"
        rm -rf "${REPO_ROOT}/cmake/external/onnx/onnx/backend/test/data/node/test_strnormalizer_export_monday_casesensintive_nochangecase"
        rm -rf "${REPO_ROOT}/cmake/external/onnx/onnx/backend/test/data/node/test_strnormalizer_export_monday_casesensintive_upper"
        rm -rf "${REPO_ROOT}/cmake/external/onnx/onnx/backend/test/data/node/test_strnormalizer_export_monday_empty_output"
    fi
    
    "${runner}" cpu node "${REPO_ROOT}/cmake/external/onnx/onnx/backend/test/data/node"

    #TODO: [AISW-164203] - Known issues with QDQ model suite
    if [ "$(uname -m)" != "aarch64" ]; then
        "${runner}" cpu float32
        "${runner}" htp qdq

        log_debug "Scrubbing old context caches"
        find "testdata/qdq-with-context-cache" -name "*_ctx.onnx" -print -delete
        "${runner}" htp qdq-with-context-cache
    fi

done

exit "${errors}"
