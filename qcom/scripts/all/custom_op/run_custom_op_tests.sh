#!/bin/sh
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# POSIX shell: runs on Linux and Android without Python or a build toolchain.
set -eu
package=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
build=$(dirname -- "$package")
if [ -f "$build/custom_op_policy.txt" ] && [ "$(cat "$build/custom_op_policy.txt")" = OFF ]; then
  echo "Custom Op fixtures are disabled for this build" >&2
  exit 1
fi
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ORT_QNN_UDO_OP_PACKAGE_DIR="$package/op_packages/htp"
unset ORT_QNN_CUSTOM_OP_DOMAINS
cd "$build"
# Some ZIP extractors discard executable permissions.
[ -x "$build/onnxruntime_provider_test" ] || chmod u+x "$build/onnxruntime_provider_test"

# Require actual executed tests, not successful processes containing only skips.
run_test() {
  name=$1
  report=$2
  rm -f -- "$report"
  "$build/onnxruntime_provider_test" "--gtest_filter=$name" "--gtest_output=xml:$report"
  [ -s "$report" ] || { echo "Missing test report: $report" >&2; exit 1; }
  if grep -q '<skipped\|<failure\|status="notrun"' "$report"; then
    echo "Custom Op tests failed or skipped: $report" >&2
    exit 1
  fi
  grep -q '<testcase ' "$report" || { echo "No Custom Op tests ran" >&2; exit 1; }
}

aot_only=0
context_root=${ORT_QNN_UDO_CONTEXT_DIR:-$build/custom_op_contexts}
targets_dir=${ORT_QNN_UDO_TARGETS_DIR:-$package/targets}
case "$(uname -s):$(uname -m)" in
  Linux:x86_64)
    arches=""
    for target in "$targets_dir"/*.txt; do
      [ -f "$target" ] || continue
      arch=$(basename -- "$target" .txt)
      arches="$arches $arch"
    done
    [ -n "$arches" ] || { echo "No packaged Custom Op target metadata" >&2; exit 1; }
    ;;
  Linux:aarch64)
    if command -v getprop >/dev/null 2>&1 && [ -n "$(getprop ro.build.version.sdk)" ]; then
      sdk_lib="$build/../../../lib"
      export LD_LIBRARY_PATH="$sdk_lib/aarch64-android:$LD_LIBRARY_PATH"
      dsp_dirs=""
      for directory in "$sdk_lib"/hexagon-v*/unsigned; do
        [ -d "$directory" ] || continue
        dsp_dirs="$dsp_dirs$directory;"
      done
      export ADSP_LIBRARY_PATH="$dsp_dirs$build;${ADSP_LIBRARY_PATH:-/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp}"
    else
      aot_only=1
      [ -s "$package/runtime/libQnnHtp.so" ] || { echo "Missing Linux ARM64 runtime" >&2; exit 1; }
      export LD_LIBRARY_PATH="$package/runtime:$LD_LIBRARY_PATH"
      export ADSP_LIBRARY_PATH="$package/runtime;$build;${ADSP_LIBRARY_PATH:-/usr/lib/rfsa/adsp;/dsp/cdsp}"
    fi
    export ORT_QNN_UDO_CONTEXT_DIR="$build"
    run_test 'QnnHTPBackendTests.UDO_AOT_QueryTarget' "$build/custom_op_target.results.xml"
    device_target=$(cat "$build/custom_op_device_target.txt")
    arches=${device_target%%:*}
    if [ -n "${ORT_QNN_UDO_REQUIRED_HTP_ARCH:-}" ] && [ "$arches" != "$ORT_QNN_UDO_REQUIRED_HTP_ARCH" ]; then
      echo "Device V$arches differs from selected CustomOp cohort V$ORT_QNN_UDO_REQUIRED_HTP_ARCH" >&2
      exit 1
    fi
    if [ "$aot_only" -eq 1 ]; then
      [ -f "$context_root/$arches/target.txt" ] || { echo "No test-generated context for device V$arches" >&2; exit 1; }
    fi
    export ADSP_LIBRARY_PATH="$ORT_QNN_UDO_OP_PACKAGE_DIR/hexagon-v$arches;$ADSP_LIBRARY_PATH"
    ;;
  *) echo "Custom Op tests support Linux x86_64, Linux aarch64 and Android aarch64" >&2; exit 1 ;;
esac


if [ "$aot_only" -eq 1 ]; then
  cmp -s "$context_root/sdk-identity.json" "$package/sdk-identity.json" || {
    echo "Test-generated contexts and the Linux ARM64 package must use the same QAIRT SDK" >&2
    exit 1
  }
  export ORT_QNN_UDO_CONTEXT_DIR="$context_root/$arches"
  export ORT_QNN_UDO_CONTEXT_TARGET="$(cat "$ORT_QNN_UDO_CONTEXT_DIR/target.txt")"
  [ "$device_target" = "$ORT_QNN_UDO_CONTEXT_TARGET" ] || { echo "Device target $device_target differs from test-generated context $ORT_QNN_UDO_CONTEXT_TARGET" >&2; exit 1; }
  run_test 'QnnHTPUdoAotTests.UDO_AOT_LoadContext' "$build/custom_op_aot_load_v$arches.results.xml"
  exit 0
fi

# Build a complete replacement beside the published root. Consumers must never
# see newly generated files certified by an identity from a previous invocation.
# Strip all trailing separators so -L checks the entry rather than its target.
while [ "${context_root%/}" != "$context_root" ]; do
  context_root=${context_root%/}
done
if [ -z "$context_root" ] || [ -L "$context_root" ] || {
  [ -e "$context_root" ] && [ ! -d "$context_root" ];
}; then
  echo "Custom Op context output root must be an actual directory or a new directory path: $context_root" >&2
  exit 1
fi
mkdir -p "$(dirname -- "$context_root")"
staging=$(mktemp -d "${context_root}.tmp.XXXXXX")
cleanup() {
  # Restore the previous complete set if publishing the replacement failed.
  if [ -d "$staging/previous" ] && [ ! -e "$context_root" ]; then
    mv -- "$staging/previous" "$context_root" || return
  fi
  rm -rf -- "$staging"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
mkdir "$staging/outputs"

run_test '*UDO_Op_MyAdd*' "$build/custom_op_jit.results.xml"
for arch in $arches; do
  # Context generation and validation belong to the test stage. Keep outputs
  # outside the packaged assets so they can also be supplied to an AOT consumer.
  export ORT_QNN_UDO_CONTEXT_DIR="$staging/outputs/$arch"
  mkdir -p "$ORT_QNN_UDO_CONTEXT_DIR"
  if [ -n "${device_target:-}" ]; then
    export ORT_QNN_UDO_CONTEXT_TARGET="$device_target"
  else
    export ORT_QNN_UDO_CONTEXT_TARGET="$(cat "$targets_dir/$arch.txt")"
  fi
  run_test 'QnnHTPUdoTests.UDO_AOT_GenerateContext' "$build/custom_op_aot_generate_v$arch.results.xml"
  run_test 'QnnHTPUdoTests.UDO_AOT_LoadContext' "$build/custom_op_aot_reload_v$arch.results.xml"
  printf '%s\n' "$ORT_QNN_UDO_CONTEXT_TARGET" > "$ORT_QNN_UDO_CONTEXT_DIR/target.txt"
done
cp "$package/sdk-identity.json" "$staging/outputs/sdk-identity.json"
# Publish only targets validated during this invocation, including Android's
# single target. Do not retain contexts produced by another SDK or test run.
if [ -e "$context_root" ]; then
  mv -- "$context_root" "$staging/previous"
fi
mv -- "$staging/outputs" "$context_root"
