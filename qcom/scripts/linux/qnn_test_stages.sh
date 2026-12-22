#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# Shared Linux provider execution, tier scopes, verdict export and target selection.
QNN_NON_ROUTED_EXCLUSIONS='QnnSnapshot_*:*/QnnSnapshot_*:QnnAcc_*:*/QnnAcc_*:QnnInteg_*:*/QnnInteg_*'
QNN_SNAPSHOT_SCOPE='QnnSnapshot_*:*/QnnSnapshot_*'
# Keep the existing variable/API names; the target inventory now includes Integration.
QNN_ACCURACY_SCOPE='QnnAcc_*:*/QnnAcc_*:QnnInteg_*:*/QnnInteg_*'
QNN_INTEGRATION_SCOPE='QnnInteg_*:*/QnnInteg_*'

qnn_partition_target_filters() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_accuracy_from_routing.py" \
        --partition-targets --snapshot-list="$1" --accuracy-list="$2" \
        --ordinary-integration-output="$3" --output="$4"
}

qnn_run_provider() {
    local binary="$1" bin_dir="$2"
    shift 2
    (
        cd "${bin_dir}"
        export LD_LIBRARY_PATH="${bin_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        if [ -n "${QNN_PROVIDER_TIMEOUT_SECONDS:-}" ]; then
            timeout "${QNN_PROVIDER_TIMEOUT_SECONDS}" "${binary}" "$@"
        else
            "${binary}" "$@"
        fi
    )
}

qnn_export_verdict() {
    local bin_dir="$1" snapshot_json="$2" snapshot_list="$3" accuracy_list="$4"
    local output="$5" snapshot_exit="$6" mode="$7" runner_exit="$8" complete="$9"
    local qairt_version ort_version source_commit
    source "${REPO_ROOT}/qcom/scripts/all/resolve_tool_versions.sh"
    qairt_version="$(resolve_qairt_version "${bin_dir}" || true)"
    ort_version="$(resolve_ort_version "${bin_dir}" || true)"
    source_commit="$(git -C "${REPO_ROOT}" rev-parse HEAD)" || return 1
    local options=()
    [ "${complete}" != true ] || options+=(--selection-complete)
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/export_accuracy_routing.py" \
        --snapshot-json="${snapshot_json}" --snapshot-list="${snapshot_list}" \
        --accuracy-list="${accuracy_list}" \
        --manifest="${QNN_UT_SNAPSHOT_GOLDEN_DIR:-${bin_dir}/no-golden-store}/manifest.json" \
        --source-commit="${source_commit}" --qairt-version="${qairt_version}" --ort-version="${ort_version}" \
        --mode="${mode}" --runner-exit="${runner_exit}" --snapshot-exit="${snapshot_exit}" \
        --output="${output}" "${options[@]}" || return 1
}

qnn_export_and_select() {
    local bin_dir="$1" snapshot_json="$2" snapshot_list="$3" accuracy_list="$4"
    local verdict="$5" filter_file="$6" snapshot_exit="$7" mode="$8" summary="$9"
    qnn_snapshot_failure_is_routing_only "${snapshot_json}" "${snapshot_exit}" || return 1
    qnn_export_verdict "${bin_dir}" "${snapshot_json}" "${snapshot_list}" "${accuracy_list}" \
        "${verdict}" "${snapshot_exit}" "${mode}" 0 true || return 1
    local qairt_version ort_version source_commit
    qairt_version="$(resolve_qairt_version "${bin_dir}" || true)"
    ort_version="$(resolve_ort_version "${bin_dir}" || true)"
    source_commit="$(git -C "${REPO_ROOT}" rev-parse HEAD)" || return 1
    if ! "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_accuracy_from_routing.py" \
        --verdict="${verdict}" --snapshot-list="${snapshot_list}" --accuracy-list="${accuracy_list}" --output="${filter_file}" \
        --source-commit="${source_commit}" --qairt-version="${qairt_version}" --ort-version="${ort_version}" \
        --summary="${summary}" --routed-only; then
        rm -f -- "${verdict}" "${filter_file}" "${summary}"
        return 1
    fi
}

qnn_snapshot_failure_is_routing_only() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_accuracy_from_routing.py" \
        --snapshot-json="$1" --snapshot-exit="$2" --check-snapshot-exit
}

qnn_write_junit_reports() {
    local bin_dir="$1" snapshot_json="$2" accuracy_json="$3" verdict="$4"
    local report_dir="${bin_dir}/snapshot_accuracy_results" tier source output
    for tier in snapshot accuracy; do
        source="${snapshot_json}"
        [ "${tier}" != accuracy ] || source="${accuracy_json}"
        output="${report_dir}/${tier}.results.xml"
        local options=()
        [ "${tier}" != accuracy ] || options+=(--routing="${verdict}" --additional-input="$(dirname "${accuracy_json}")/integration_results.json")
        if "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/gtest_json_to_junit_xml.py" \
            --input="${source}" --output="${output}" "${options[@]}"; then
            if [ -f "${output}" ] && [ -n "${GITHUB_OUTPUT:-}" ]; then
                printf '%s_junit_path=%s\n' "${tier}" "${output}" >> "${GITHUB_OUTPUT}" || \
                    echo "WARNING: Could not publish ${tier} JUnit path." >&2
            fi
        else
            echo "WARNING: ${tier} JUnit conversion failed; test verdict is unchanged." >&2
        fi
    done
}

qnn_check_accuracy_completeness() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_accuracy_from_routing.py" \
        --check-accuracy-completeness --snapshot-list="$1" --accuracy-list="$2"
}
