#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# Shared Linux provider execution, tier scopes, verdict export and target selection.
QNN_NON_ROUTED_EXCLUSIONS='QnnSnapshot_*:*/QnnSnapshot_*:QnnAcc_*:*/QnnAcc_*:QnnInteg_*:*/QnnInteg_*'
QNN_SNAPSHOT_SCOPE='QnnSnapshot_*:*/QnnSnapshot_*'
# Full registered Accuracy/Integration target inventory.
QNN_TARGET_SCOPE='QnnAcc_*:*/QnnAcc_*:QnnInteg_*:*/QnnInteg_*'
# Compatibility alias for external callers using the former scope name.
QNN_ACCURACY_SCOPE="${QNN_TARGET_SCOPE}"
QNN_INTEGRATION_SCOPE='QnnInteg_*:*/QnnInteg_*'

qnn_partition_target_filters() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_tests_from_routing.py" \
        --partition-targets --snapshot-list="$1" --target-list="$2" \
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
    local bin_dir="$1" snapshot_json="$2" snapshot_list="$3" target_list="$4"
    local output="$5" snapshot_exit="$6" mode="$7" runner_exit="$8" complete="$9"
    local qairt_version ort_version source_commit
    source "${REPO_ROOT}/qcom/scripts/all/resolve_tool_versions.sh"
    qairt_version="$(resolve_qairt_version "${bin_dir}" || true)"
    ort_version="$(resolve_ort_version "${bin_dir}" || true)"
    source_commit="$(git -C "${REPO_ROOT}" rev-parse HEAD)" || return 1
    local options=()
    [ "${complete}" != true ] || options+=(--selection-complete)
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/export_snapshot_routing.py" \
        --snapshot-json="${snapshot_json}" --snapshot-list="${snapshot_list}" \
        --target-list="${target_list}" \
        --manifest="${QNN_UT_SNAPSHOT_GOLDEN_DIR:-${bin_dir}/no-golden-store}/manifest.json" \
        --source-commit="${source_commit}" --qairt-version="${qairt_version}" --ort-version="${ort_version}" \
        --mode="${mode}" --runner-exit="${runner_exit}" --snapshot-exit="${snapshot_exit}" \
        --output="${output}" "${options[@]}" || return 1
}

qnn_export_and_select() {
    local bin_dir="$1" snapshot_json="$2" snapshot_list="$3" target_list="$4"
    local verdict="$5" filter_file="$6" snapshot_exit="$7" mode="$8" summary="$9"
    qnn_snapshot_failure_is_routing_only "${snapshot_json}" "${snapshot_exit}" || return 1
    qnn_export_verdict "${bin_dir}" "${snapshot_json}" "${snapshot_list}" "${target_list}" \
        "${verdict}" "${snapshot_exit}" "${mode}" 0 true || return 1
    local qairt_version ort_version source_commit
    qairt_version="$(resolve_qairt_version "${bin_dir}" || true)"
    ort_version="$(resolve_ort_version "${bin_dir}" || true)"
    source_commit="$(git -C "${REPO_ROOT}" rev-parse HEAD)" || return 1
    if ! "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_tests_from_routing.py" \
        --verdict="${verdict}" --snapshot-list="${snapshot_list}" --target-list="${target_list}" --output="${filter_file}" \
        --source-commit="${source_commit}" --qairt-version="${qairt_version}" --ort-version="${ort_version}" \
        --summary="${summary}" --routed-only; then
        rm -f -- "${verdict}" "${filter_file}" "${summary}"
        return 1
    fi
}

qnn_snapshot_failure_is_routing_only() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_tests_from_routing.py" \
        --snapshot-json="$1" --snapshot-exit="$2" --check-snapshot-exit
}

qnn_write_junit_reports() {
    local bin_dir="$1" snapshot_json="$2" target_json="$3" verdict="$4"
    local report_dir="${bin_dir}/snapshot_accuracy_results" report_kind legacy_kind source output
    for report_kind in snapshot target; do
        source="${snapshot_json}"
        legacy_kind="${report_kind}"
        local options=()
        if [ "${report_kind}" = target ]; then
            source="${target_json}"
            legacy_kind=accuracy
            options+=(--routing="${verdict}" --additional-input="$(dirname "${target_json}")/integration_results.json")
        fi
        # Preserve XML filenames and the former output key for existing consumers.
        output="${report_dir}/${legacy_kind}.results.xml"
        if "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/gtest_json_to_junit_xml.py" \
            --input="${source}" --output="${output}" "${options[@]}"; then
            if [ -f "${output}" ] && [ -n "${GITHUB_OUTPUT:-}" ]; then
                printf '%s_junit_path=%s\n' "${report_kind}" "${output}" >> "${GITHUB_OUTPUT}" || \
                    echo "WARNING: Could not publish ${report_kind} JUnit path." >&2
                if [ "${report_kind}" = target ]; then
                    printf 'accuracy_junit_path=%s\n' "${output}" >> "${GITHUB_OUTPUT}" || \
                        echo "WARNING: Could not publish legacy Accuracy JUnit path." >&2
                fi
            fi
        else
            echo "WARNING: ${report_kind} JUnit conversion failed; test verdict is unchanged." >&2
        fi
    done
}

qnn_check_graph_partners() {
    "${PYTHON_BIN:-python3}" "${REPO_ROOT}/qcom/scripts/all/select_tests_from_routing.py" \
        --check-graph-partners --snapshot-list="$1" --target-list="$2"
}

# Legacy helper name retained for callers outside this checkout.
qnn_check_accuracy_completeness() {
    qnn_check_graph_partners "$@"
}
