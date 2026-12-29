#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT
#
# Publish QNN EP unit-test golden files to Artifactory.
#
# Thin orchestrator over run_snapshot_accuracy.sh:
#   1. Regenerate goldens into the golden store (--generate-goldens writes them,
#      then runs the accuracy tier to verify numerical correctness).
#   2. Read the accuracy JSON report to find which op GROUPS actually PASSED.
#   3. Package ONLY the passing groups' goldens + a version-stamped manifest.json.
#   4. Upload to Artifactory: a uniquely identified archive, then mutable
#      latest/ pointers for both the package and its version manifest.
#
# A group is published iff every one of its QnnAcc_<Group>_Accuracy[_<Variant>]Test
# cases PASSED (result COMPLETED, no failures). A group with any DRIFT/SKIPPED case is
# excluded and logged — we never stamp a golden as "known good at version X"
# unless the numerical gate agreed at that version.
#
# The manifest's qairt/ort versions come from resolve_tool_versions.sh, the same
# resolver the gate uses, so the version the store is stamped with is exactly
# the version the gate later compares against.
#
# SAFETY: default is dry-run. --publish is required to actually upload (it
# overwrites the shared latest/ pointer — a destructive, never-implicit action).
#
# Usage:
#   bash publish_goldens.sh --build-dir=<path> [options]
#
#   --build-dir=<path>    Required. Build root (passed through to
#                         run_snapshot_accuracy.sh).
#   --golden-dir=<path>   Golden store root. Default: $QNN_UT_SNAPSHOT_GOLDEN_DIR.
#                         Die if neither is set.
#   --filter=<g1,g2,...>  Scope regen to these op groups (passed through).
#   --repo-subpath=<p>    Artifactory path prefix. Default:
#                         "ci/qnn-ep-test-store/snapshot-goldens".
#   --golden-profile=<p>  Required execution profile. Published below the
#                         repo subpath (for example, linux-x86_64-htp-simulator).
#   --dry-run             Do everything except the jf upload; print the exact
#                         jf commands. (Default when neither flag is given.)
#   --publish             Actually upload. Requires JF_URL / JF_ACCESS_TOKEN /
#                         BUILD_ARTIFACTORY_REPO.
#   --skip-regen          Reuse existing goldens + accuracy results (re-publish).
#   -h|--help

REPO_ROOT=$(git rev-parse --show-toplevel)

source "${REPO_ROOT}/qcom/scripts/linux/common.sh"
# shellcheck source=../all/resolve_tool_versions.sh
source "${REPO_ROOT}/qcom/scripts/all/resolve_tool_versions.sh"

set_strict_mode

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
build_dir=""
golden_dir=""
filter_groups=""
repo_subpath="ci/qnn-ep-test-store/snapshot-goldens"
golden_profile=""
dry_run=false
publish=false
skip_regen=false
mode_flag_given=false
python_bin="${PYTHON_BIN:-python3}"

for arg in "$@"; do
    case "${arg}" in
        --build-dir=*)    build_dir="${arg#--build-dir=}" ;;
        --golden-dir=*)   golden_dir="${arg#--golden-dir=}" ;;
        --filter=*)       filter_groups="${arg#--filter=}" ;;
        --repo-subpath=*) repo_subpath="${arg#--repo-subpath=}" ;;
        --golden-profile=*) golden_profile="${arg#--golden-profile=}" ;;
        --dry-run)        dry_run=true;  mode_flag_given=true ;;
        --publish)        publish=true;  mode_flag_given=true ;;
        --skip-regen)     skip_regen=true ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") --build-dir=<path> [options]

Regenerate QNN EP unit-test goldens, keep only accuracy-PASSING groups, and
publish them (+ a version-stamped manifest.json) to Artifactory.

  --build-dir=<path>    Required. Build root (passthrough to run_snapshot_accuracy.sh).
  --golden-dir=<path>   Golden store root. Default: \$QNN_UT_SNAPSHOT_GOLDEN_DIR.
  --filter=<g1,g2,...>  Scope regen to these op groups (passthrough).
  --repo-subpath=<p>    Artifactory path prefix. Default: ci/qnn-ep-test-store/snapshot-goldens.
  --golden-profile=<p>  Required execution profile under the repo subpath.
  --dry-run             Do everything except upload; print the jf commands.
  --publish             Actually upload. Requires JF_URL / JF_ACCESS_TOKEN /
                        BUILD_ARTIFACTORY_REPO.
  --skip-regen          Reuse existing goldens + accuracy results.

Default when neither --dry-run nor --publish is given: dry-run (safe).
EOF
            exit 0
            ;;
        *) die "Unknown argument: ${arg}" ;;
    esac
done

# ---------------------------------------------------------------------------
# Validate arguments & resolve defaults
# ---------------------------------------------------------------------------
if [ -z "${build_dir}" ]; then
    die "--build-dir is required. Run with --help for usage."
fi

if [[ ! "${golden_profile}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    die "--golden-profile is required and may contain only letters, digits, '.', '_', and '-'."
fi

if [ "${publish}" = true ] && [ "${dry_run}" = true ]; then
    die "--dry-run and --publish are mutually exclusive."
fi

# Default-safe: neither flag -> dry-run.
if [ "${mode_flag_given}" = false ]; then
    dry_run=true
    log_warn "Neither --dry-run nor --publish given; defaulting to dry-run (no upload)."
fi

# Golden store root: explicit flag, else env. No implicit creation.
if [ -z "${golden_dir}" ]; then
    golden_dir="${QNN_UT_SNAPSHOT_GOLDEN_DIR:-}"
fi
if [ -z "${golden_dir}" ]; then
    die "Golden store root unknown. Pass --golden-dir=<path> or set QNN_UT_SNAPSHOT_GOLDEN_DIR."
fi

# ---------------------------------------------------------------------------
# Early tool probes — fail before the expensive regen, not after.
# ---------------------------------------------------------------------------
for tool in "${python_bin}" git; do
    command -v "${tool}" &>/dev/null || die "Required tool not found in PATH: ${tool}"
done

if [ "${publish}" = true ]; then
    command -v jf &>/dev/null || die "--publish requires the JFrog CLI (jf) in PATH."
    : "${JF_URL:?--publish requires JF_URL}"
    : "${JF_ACCESS_TOKEN:?--publish requires JF_ACCESS_TOKEN}"
    : "${BUILD_ARTIFACTORY_REPO:?--publish requires BUILD_ARTIFACTORY_REPO}"
fi

log_info "=== QNN EP Golden Publisher ==="
log_info "build_dir    : ${build_dir}"
log_info "golden_dir   : ${golden_dir}"
log_info "repo_subpath : ${repo_subpath}"
log_info "profile      : ${golden_profile}"
if [ -n "${filter_groups}" ]; then
    log_info "filter       : ${filter_groups}"
fi
if [ "${publish}" = true ]; then
    log_info "mode         : PUBLISH (will upload)"
else
    log_info "mode         : dry-run (no upload)"
fi

# ---------------------------------------------------------------------------
# Regenerate goldens + verify accuracy
# ---------------------------------------------------------------------------
runner="${REPO_ROOT}/qcom/scripts/all/run_snapshot_accuracy.sh"

if [ "${skip_regen}" = true ]; then
    log_info "--- Skipping regen (--skip-regen); reusing existing goldens + results ---"
    [ -d "${golden_dir}" ] || die "--skip-regen but golden dir does not exist: ${golden_dir}"
else
    log_info "--- Regenerating goldens + verifying accuracy ---"
    [ -x "${runner}" ] || die "run_snapshot_accuracy.sh not found or not executable: ${runner}"

    regen_exit=0
    regen_args=(--build-dir="${build_dir}" --generate-goldens)
    if [ -n "${filter_groups}" ]; then
        regen_args+=(--filter="${filter_groups}")
    fi
    # The snapshot tests read the golden store root from the environment.
    QNN_UT_SNAPSHOT_GOLDEN_DIR="${golden_dir}" "${runner}" "${regen_args[@]}" || regen_exit=$?

    case "${regen_exit}" in
        0)
            log_info "Regen OK: goldens written and accuracy verified."
            ;;
        1)
            log_warn "Regen reported an accuracy regression (exit 1)."
            log_warn "Some groups FAILED accuracy. Continuing to publish ONLY the passing subset."
            ;;
        *)
            die "run_snapshot_accuracy.sh setup error (exit ${regen_exit}). Aborting; nothing published."
            ;;
    esac
fi

# ---------------------------------------------------------------------------
# Locate the accuracy JSON report (replicate run_snapshot_accuracy.sh bin_dir search).
# ---------------------------------------------------------------------------
build_dir_abs="$(realpath "${build_dir}")"
bin_dir=""
for cfg in RelWithDebInfo Release Debug; do
    for name in onnxruntime_provider_test onnxruntime_provider_test.exe; do
        if [ -x "${build_dir_abs}/${cfg}/${name}" ]; then
            bin_dir="${build_dir_abs}/${cfg}"
            break 2
        fi
    done
done
if [ -z "${bin_dir}" ]; then
    for name in onnxruntime_provider_test onnxruntime_provider_test.exe; do
        if [ -x "${build_dir_abs}/${name}" ]; then
            bin_dir="${build_dir_abs}"
            break
        fi
    done
fi
[ -n "${bin_dir}" ] || die "onnxruntime_provider_test not found under ${build_dir_abs}."

accuracy_json="${bin_dir}/snapshot_accuracy_results/accuracy_results.json"
if [ ! -f "${accuracy_json}" ]; then
    die "Accuracy report not found: ${accuracy_json}. The accuracy tier must run to \
prove which groups pass (is QNN_EP_ENABLE_ACCURACY_TESTS enabled?). Refusing to publish \
goldens with no pass evidence."
fi
log_info "Accuracy report: ${accuracy_json}"

# ---------------------------------------------------------------------------
# Select PASSING groups from the accuracy report.
# ---------------------------------------------------------------------------
filter_script="${REPO_ROOT}/qcom/scripts/linux/filter_accuracy_pass_groups.py"
filter_output=""
if filter_output="$("${python_bin}" "${filter_script}" "${accuracy_json}")"; then
    :
else
    filter_exit=$?
    case "${filter_exit}" in
        1)
            # The filter found no passing groups. Keep the existing error below.
            ;;
        2)
            die "Failed to read or parse accuracy report ${accuracy_json}."
            ;;
        *)
            die "Failed to filter passing groups from ${accuracy_json} (exit ${filter_exit})."
            ;;
    esac
fi

pass_groups=()
if [ -n "${filter_output}" ]; then
    # Windows Python can emit CRLF when the filter runs under Git Bash.
    mapfile -t pass_groups <<< "${filter_output//$'\r'/}"
fi

if [ "${#pass_groups[@]}" -eq 0 ]; then
    die "No group passed accuracy. Nothing to publish."
fi
log_info "Passing groups: ${pass_groups[*]}"

# ---------------------------------------------------------------------------
# Stage the passing groups' goldens into a temp tree (preserve relative paths).
#
# Golden layout (snapshot_golden_utils.h): $GOLDEN_DIR/<tier>/builder/opbuilder/
# <op_stem>/<Case>.json. The op_stem is the leaf dir basename; we match it
# against pass groups case-insensitively with underscores removed (Clip->clip,
# GeluFusion->gelu_fusion). Both the snapshot and session_snapshot tiers of a
# passing group are collected.
# ---------------------------------------------------------------------------
[ -d "${golden_dir}" ] || die "Golden dir does not exist: ${golden_dir}"
golden_dir_abs="$(realpath "${golden_dir}")"

staging="$(mktemp -d)"
trap 'rm -rf "${staging}"' EXIT

_munge() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -d '_'; }

declare -A pass_munged=()
for g in "${pass_groups[@]}"; do
    pass_munged["$(_munge "${g}")"]=1
done

golden_count=0
declare -A excluded_leaf=()

while IFS= read -r -d '' jf_file; do
    rel="${jf_file#"${golden_dir_abs}"/}"
    leaf_dir="$(dirname "${rel}")"
    leaf_name="$(basename "${leaf_dir}")"
    # Inverse's golden directory comes from inverse_op_test.cc in both tiers.
    if [ "${leaf_name}" = "inverse_op" ]; then
        leaf_name="inverse"
    fi
    if [ -n "${pass_munged[$(_munge "${leaf_name}")]:-}" ]; then
        mkdir -p "${staging}/${leaf_dir}"
        cp "${jf_file}" "${staging}/${rel}"
        golden_count=$((golden_count + 1))
    else
        excluded_leaf["${leaf_dir}"]=1
    fi
done < <(find "${golden_dir_abs}" -type f -name '*.json' -print0)

if [ "${#excluded_leaf[@]}" -gt 0 ]; then
    log_info "Excluded (not in a passing group):"
    for d in "${!excluded_leaf[@]}"; do
        log_info "  ${d}"
    done
fi

if [ "${golden_count}" -eq 0 ]; then
    die "Passing groups (${pass_groups[*]}) matched no golden files under ${golden_dir_abs}."
fi
log_info "Staged ${golden_count} golden file(s); ${#pass_groups[@]} group(s) passed accuracy."

# ---------------------------------------------------------------------------
# Write manifest.json (version-stamped by resolve_tool_versions.sh). This same
# file is packaged in goldens.zip and published as the lightweight sidecar that
# consumers can inspect before downloading the package.
# ---------------------------------------------------------------------------
qairt_version="$(resolve_qairt_version "${bin_dir}")" \
    || die "QAIRT version undeterminable (checked ${bin_dir}/CMakeCache.txt) — refusing to produce an unversioned manifest."
ort_version="$(resolve_ort_version "${bin_dir}")" \
    || die "ORT version undeterminable (checked ${bin_dir}/CMakeCache.txt and _deps/ort_core-src) — refusing to produce an unversioned manifest."

git_sha="$(git -C "${REPO_ROOT}" rev-parse --short=10 HEAD)"
generated_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
utc_date="$(date -u +%Y%m%d)"

# Archive keys are unique per GitHub workflow run and rerun attempt.
if [ -n "${GITHUB_RUN_ID:-}" ]; then
    [[ "${GITHUB_RUN_ID}" =~ ^[0-9]+$ ]] || die "Invalid GITHUB_RUN_ID: ${GITHUB_RUN_ID}"
    github_run_attempt="${GITHUB_RUN_ATTEMPT:-1}"
    [[ "${github_run_attempt}" =~ ^[0-9]+$ ]] || die "Invalid GITHUB_RUN_ATTEMPT: ${github_run_attempt}"
    archive_id="${utc_date}-${git_sha}-gh${GITHUB_RUN_ID}-a${github_run_attempt}"
else
    archive_id="${utc_date}-${git_sha}-local-$(date -u +%H%M%S)-$$"
fi

# Build the passing-groups JSON array and manifest via python3 (safe quoting).
MANIFEST_QAIRT="${qairt_version}" \
MANIFEST_ORT="${ort_version}" \
MANIFEST_SHA="${git_sha}" \
MANIFEST_UTC="${generated_utc}" \
MANIFEST_ARCHIVE_ID="${archive_id}" \
MANIFEST_COUNT="${golden_count}" \
MANIFEST_GROUPS="$(IFS=,; printf '%s' "${pass_groups[*]}")" \
MANIFEST_PROFILE="${golden_profile}" \
"${python_bin}" - "${staging}/manifest.json" <<'PYEOF'
import json, os, sys

groups = [g for g in os.environ["MANIFEST_GROUPS"].split(",") if g]
manifest = {
    "golden_profile": os.environ["MANIFEST_PROFILE"],
    "qairt_version": os.environ["MANIFEST_QAIRT"],
    "ort_version": os.environ["MANIFEST_ORT"],
    "git_sha": os.environ["MANIFEST_SHA"],
    "generated_utc": os.environ["MANIFEST_UTC"],
    "archive_id": os.environ["MANIFEST_ARCHIVE_ID"],
    "passing_groups": groups,
    "golden_count": int(os.environ["MANIFEST_COUNT"]),
    "generator": "publish_goldens.sh",
}
with open(sys.argv[1], "w") as f:
    json.dump(manifest, f, indent=2, sort_keys=True)
    f.write("\n")
PYEOF

log_info "manifest.json: profile=${golden_profile} qairt=${qairt_version} ort=${ort_version} sha=${git_sha} archive=${archive_id} groups=[${pass_groups[*]}] count=${golden_count}"

# ---------------------------------------------------------------------------
# Zip the staging tree. Archive root = manifest.json + tier subdirs.
# ---------------------------------------------------------------------------
zip_path="${staging}/goldens.zip"
"${python_bin}" - "${staging}" "${zip_path}" <<PYEOF
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
archive_path = Path(sys.argv[2])
files = sorted(path for path in root.rglob("*") if path.is_file() and path != archive_path)
with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, path.relative_to(root).as_posix())
PYEOF
log_info "Packaged: goldens.zip ($(du -h "${zip_path}" | cut -f1))"

# ---------------------------------------------------------------------------
# Upload: uniquely keyed archive first, then the mutable latest/ pointers.
# ---------------------------------------------------------------------------
if [ "${publish}" = true ]; then
    dest_base="${BUILD_ARTIFACTORY_REPO}/${repo_subpath}/${golden_profile}"
else
    dest_base="<BUILD_ARTIFACTORY_REPO>/${repo_subpath}/${golden_profile}"
fi
archive_dir="${dest_base}/archive/${archive_id}"
archive_manifest_dest="${archive_dir}/manifest.json"
archive_zip_dest="${archive_dir}/goldens.zip"
latest_manifest_dest="${dest_base}/latest/manifest.json"
latest_zip_dest="${dest_base}/latest/goldens.zip"
manifest_path="${staging}/manifest.json"

if [ "${publish}" = true ]; then
    log_info "--- Uploading archive, then latest manifest + package ---"
    jf rt upload --flat "${manifest_path}" "${archive_manifest_dest}"
    jf rt upload --flat "${zip_path}" "${archive_zip_dest}"
    jf rt upload --flat "${manifest_path}" "${latest_manifest_dest}"
    jf rt upload --flat "${zip_path}" "${latest_zip_dest}"
    log_info "=== Published ==="
    log_info "archive manifest: ${archive_manifest_dest}"
    log_info "archive package : ${archive_zip_dest}"
    log_info "latest manifest : ${latest_manifest_dest}"
    log_info "latest package  : ${latest_zip_dest}"
else
    log_info "--- DRY-RUN: would upload with these commands ---"
    log_info "jf rt upload --flat \"${manifest_path}\" \"${archive_manifest_dest}\""
    log_info "jf rt upload --flat \"${zip_path}\" \"${archive_zip_dest}\""
    log_info "jf rt upload --flat \"${manifest_path}\" \"${latest_manifest_dest}\""
    log_info "jf rt upload --flat \"${zip_path}\" \"${latest_zip_dest}\""
    log_warn "Dry-run: nothing uploaded. Re-run with --publish to upload."
fi
