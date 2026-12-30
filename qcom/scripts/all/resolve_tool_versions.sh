#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT
#
# Single source of truth for the QAIRT + ORT version strings that stamp the QNN
# EP unit-test golden store. Shared by the manifest WRITER (publish_goldens.sh)
# and — once it rebases on top of this script — the gate READER
# (the shared verdict selector). Keeping one resolver on both sides guarantees the manifest
# is stamped with the same version string the gate later compares against.
#
# This file is dual-mode:
#   * Executable  -> prints versions to stdout (CLI below).
#   * Sourceable  -> exposes resolver functions resolve_qairt_version /
#                    resolve_ort_version for other scripts to call directly.
#
# CLI:
#   resolve_tool_versions.sh --bin-dir=<path> [qairt|ort|both]   (default: both)
#     qairt  -> print QAIRT version, or exit 3 if undeterminable
#     ort    -> print ORT version,   or exit 3 if undeterminable
#     both   -> print "qairt=<v>\nort=<v>"; exit 3 if EITHER is undeterminable
#
# Exit codes:
#   0  success
#   2  usage error (unknown argument / missing --bin-dir)
#   3  version undeterminable (graceful — callers treat this as a safe signal:
#      no version -> refuse to stamp a manifest / fall back to a full accuracy run)
# (1 and 99 are deliberately avoided so callers can distinguish "undeterminable"
#  from a generic die/setup failure.)
#
# The Linux archive-backed test job sets QNN_TEST_INPUTS_FROM_ARCHIVE=1.
# In that mode, only <bin_dir>/qairt-sdk.yaml and the producer ORT version stamp
# describe the producer build. Missing metadata is undeterminable; cached
# absolute SDK/ORT paths and the consumer's installations are never consulted.
# Prebuilt inputs use ort-runtime-version.txt; source inputs use the routing-only
# ort-source-version.txt, keeping the legacy source testdata contract unchanged.
# Native builds retain the precedence documented below.
#
# Both native resolvers key off <bin_dir>, the directory containing
# onnxruntime_provider_test / accuracy_results.json. CMakeCache.txt may be
# there (Linux) or at its build-root parent (Windows). This -- not an env var --
# is the source of truth: no current CI workflow ever exports
# QAIRT_SDK_ROOT/QNN_SDK_ROOT/SNPE_ROOT/ORT_PREBUILT_ROOT, so build_and_test.py
# always lets the underlying build auto-fetch QAIRT + ORT. CMake records
# whatever path it actually resolved into CMakeCache.txt regardless of whether
# it was auto-fetched or explicitly given, so reading the build's own record is
# a strict superset of reading an env var that's never set in practice.
#
# QAIRT version precedence:
#   1. <bin_dir>/CMakeCache.txt's `onnxruntime_QNN_HOME` entry -> that root's
#      sdk.yaml `version:` key (see cmake/onnxruntime_providers_qnn.cmake,
#      which extracts the same value the same way at configure time).
#   2. the configured build's qairt-sdk.yaml copy, for container-local SDK paths.
#   3. otherwise undeterminable.
#
# ORT version precedence:
#   1. <bin_dir>/CMakeCache.txt's `onnxruntime_ORT_HOME` entry (set only when
#      --ort-prebuilt was passed; no current CI does) -> VERSION_NUMBER then
#      VERSION under that root.
#   2. otherwise, <bin_dir>/_deps/ort_core-src/VERSION_NUMBER -- the FetchContent
#      source tree CMake pulls ORT into when no prebuilt is given (see
#      cmake/external/onnxruntime_external_deps.cmake); this is the path every
#      current CI build takes.
#   3. otherwise undeterminable.
#
# This deliberately does NOT read repo-root VERSION_NUMBER: that file is the
# onnxruntime-qnn PLUGIN/wheel version (get_ort_version(), build.py:27-28, used
# only to name the wheel), NOT the ORT RUNTIME version.

_rtv_log_err() {
    printf 'ERROR: %s\n' "$*" >&2
}

# ---------------------------------------------------------------------------
# _rtv_trim <string>
#   Echo the argument with leading/trailing whitespace removed. Always succeeds.
# ---------------------------------------------------------------------------
_rtv_trim() {
    printf '%s' "$1" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'
}

# ---------------------------------------------------------------------------
# _rtv_parse_sdk_yaml_version <sdk.yaml path>
#   Parse a flat-YAML `version:` value. Echoes the trimmed, unquoted value and
#   returns 0 on success; returns 1 with no output otherwise. The first matching
#   line wins, mirroring the gate's re.match behavior. The regex is intentionally
#   loose (case-insensitive key); both sides pin it together when a real SDK
#   layout lands.
# ---------------------------------------------------------------------------
_rtv_parse_sdk_yaml_version() {
    local sdk_yaml="$1"
    [ -f "${sdk_yaml}" ] || return 1
    local line
    line="$(grep -m1 -E '^[[:space:]]*[Vv]ersion[[:space:]]*:' "${sdk_yaml}" 2>/dev/null || true)"
    [ -n "${line}" ] || return 1
    local value
    value="$(_rtv_trim "${line#*:}")"
    # Strip a single pair of surrounding single or double quotes.
    value="${value#[\"\']}"
    value="${value%[\"\']}"
    [ -n "${value}" ] || return 1
    printf '%s' "${value}"
    return 0
}

# ---------------------------------------------------------------------------
# _rtv_read_cmake_cache_var <CMakeCache.txt path> <var name>
#   Echo the value of a `<var>:<type>=<value>` cache entry, or return 1 with no
#   output if the file or entry is missing.
# ---------------------------------------------------------------------------
_rtv_read_cmake_cache_var() {
    local cache="$1" var="$2"
    [ -f "${cache}" ] || return 1
    local line
    line="$(grep -m1 -E "^${var}:" "${cache}" 2>/dev/null || true)"
    [ -n "${line}" ] || return 1
    local value="${line#*=}"
    [ -n "${value}" ] || return 1
    printf '%s' "${value}"
    return 0
}

# Return the cache nearest to a test binary. Single-config Linux builds place
# it alongside the binary, while Windows multi-config builds place it at the
# build root above one or more configuration directories.
_rtv_find_cmake_cache() {
    local dir="$1" candidate
    for candidate in "${dir}/CMakeCache.txt" \
                     "$(dirname "${dir}")/CMakeCache.txt" \
                     "$(dirname "$(dirname "${dir}")")/CMakeCache.txt"; do
        if [ -f "${candidate}" ]; then
            printf '%s' "${candidate}"
            return 0
        fi
    done
    return 1
}

# ---------------------------------------------------------------------------
# resolve_qairt_version <bin_dir>
#   Echo the resolved QAIRT version + return 0, or return 1 with no output.
# ---------------------------------------------------------------------------
resolve_qairt_version() {
    local bin_dir="$1"
    if [ "${QNN_TEST_INPUTS_FROM_ARCHIVE:-0}" = 1 ]; then
        _rtv_parse_sdk_yaml_version "${bin_dir}/qairt-sdk.yaml"
        return $?
    fi
    local cache qnn_home
    cache="$(_rtv_find_cmake_cache "${bin_dir}")" || return 1
    qnn_home="$(_rtv_read_cmake_cache_var "${cache}" "onnxruntime_QNN_HOME")" || return 1
    if [ -f "${qnn_home}/sdk.yaml" ]; then
        _rtv_parse_sdk_yaml_version "${qnn_home}/sdk.yaml"
    else
        _rtv_parse_sdk_yaml_version "$(dirname "${cache}")/qairt-sdk.yaml"
    fi
}

# ---------------------------------------------------------------------------
# resolve_ort_version <bin_dir>
#   Echo the resolved ORT version + return 0, or return 1 with no output.
# ---------------------------------------------------------------------------
resolve_ort_version() {
    local bin_dir="$1"
    if [ "${QNN_TEST_INPUTS_FROM_ARCHIVE:-0}" = 1 ]; then
        local version_file="${bin_dir}/ort-runtime-version.txt" version
        if [ ! -e "${version_file}" ]; then
            version_file="${bin_dir}/ort-source-version.txt"
        fi
        [ -f "${version_file}" ] || return 1
        version="$(_rtv_trim "$(head -n1 "${version_file}" 2>/dev/null || true)")"
        [ -n "${version}" ] || return 1
        printf '%s' "${version}"
        return 0
    fi
    local cache cache_dir ort_home v f
    cache="$(_rtv_find_cmake_cache "${bin_dir}")" || return 1
    cache_dir="$(dirname "${cache}")"
    if ort_home="$(_rtv_read_cmake_cache_var "${cache}" "onnxruntime_ORT_HOME")"; then
        for f in "${ort_home}/VERSION_NUMBER" "${ort_home}/VERSION"; do
            [ -f "${f}" ] || continue
            v="$(_rtv_trim "$(head -n1 "${f}" 2>/dev/null || true)")"
            if [ -n "${v}" ]; then
                printf '%s' "${v}"
                return 0
            fi
        done
    fi
    # No prebuilt given -> CMake FetchContent-ed ORT's own source tree.
    local fc="${cache_dir}/_deps/ort_core-src/VERSION_NUMBER"
    if [ -f "${fc}" ]; then
        v="$(_rtv_trim "$(head -n1 "${fc}" 2>/dev/null || true)")"
        if [ -n "${v}" ]; then
            printf '%s' "${v}"
            return 0
        fi
    fi
    return 1
}

_rtv_log_unresolved_version() {
    local tool="$1" bin_dir="$2" hint
    case "${tool}:${QNN_TEST_INPUTS_FROM_ARCHIVE:-0}" in
        QAIRT:1) hint="check the extracted qairt-sdk.yaml" ;;
        ORT:1) hint="check the extracted ort-runtime-version.txt or ort-source-version.txt" ;;
        QAIRT:*) hint="check CMakeCache.txt (onnxruntime_QNN_HOME) and the configured SDK manifest (sdk.yaml or qairt-sdk.yaml)" ;;
        ORT:*) hint="check CMakeCache.txt (onnxruntime_ORT_HOME) or _deps/ort_core-src/VERSION_NUMBER" ;;
    esac
    _rtv_log_err "${tool} version undeterminable for ${bin_dir}; ${hint}."
}

_rtv_usage() {
    cat >&2 <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") --bin-dir=<path> [qairt|ort|both]

  --bin-dir=<path>  Required. Build output dir containing version metadata
                     (e.g. build/linux-x86_64/RelWithDebInfo).
  qairt   Print the resolved QAIRT version (exit 3 if undeterminable).
  ort     Print the resolved ORT version   (exit 3 if undeterminable).
  both    Print "qairt=<v>" and "ort=<v>" (default; exit 3 if either is
          undeterminable).

Exit codes: 0 success / 2 usage error / 3 version undeterminable.
EOF
}

main() {
    set -euo pipefail
    local bin_dir="" what="both"
    for arg in "$@"; do
        case "${arg}" in
            --bin-dir=*)
                bin_dir="${arg#--bin-dir=}"
                ;;
            qairt|ort|both)
                what="${arg}"
                ;;
            -h|--help)
                _rtv_usage
                return 0
                ;;
            *)
                _rtv_log_err "Unknown argument: ${arg}"
                _rtv_usage
                return 2
                ;;
        esac
    done
    if [ -z "${bin_dir}" ]; then
        _rtv_log_err "--bin-dir=<path> is required."
        _rtv_usage
        return 2
    fi

    case "${what}" in
        qairt)
            local v
            if v="$(resolve_qairt_version "${bin_dir}")"; then
                printf '%s\n' "${v}"
                return 0
            fi
            _rtv_log_unresolved_version QAIRT "${bin_dir}"
            return 3
            ;;
        ort)
            local v
            if v="$(resolve_ort_version "${bin_dir}")"; then
                printf '%s\n' "${v}"
                return 0
            fi
            _rtv_log_unresolved_version ORT "${bin_dir}"
            return 3
            ;;
        both)
            local qv ov rc=0
            if ! qv="$(resolve_qairt_version "${bin_dir}")"; then
                rc=3
                _rtv_log_unresolved_version QAIRT "${bin_dir}"
            fi
            if ! ov="$(resolve_ort_version "${bin_dir}")"; then
                rc=3
                _rtv_log_unresolved_version ORT "${bin_dir}"
            fi
            if [ "${rc}" -ne 0 ]; then
                return 3
            fi
            printf 'qairt=%s\n' "${qv}"
            printf 'ort=%s\n' "${ov}"
            return 0
            ;;
    esac
}

# Dual-mode: run main only when executed directly, not when sourced.
if [ "${BASH_SOURCE[0]}" == "${0}" ]; then
    main "$@"
    exit $?
fi
