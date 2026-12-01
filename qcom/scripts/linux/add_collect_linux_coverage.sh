#!/usr/bin/env bash
set -euo pipefail

repo_root=""
build_dir="build/linux-x86_64"
config="RelWithDebInfo"
output_dir=""
test_filter=""

usage() {
  cat <<'EOF'
Usage: collect_linux_coverage.sh --repo-root=<path> --output-dir=<path> --test-filter=<filter> [options]

Options:
  --build-dir=<path>  Build root relative to repo root or absolute path.
  --config=<name>     Build configuration. Default: RelWithDebInfo.
EOF
}

for arg in "$@"; do
  case "${arg}" in
    --repo-root=*) repo_root="${arg#*=}" ;;
    --build-dir=*) build_dir="${arg#*=}" ;;
    --config=*) config="${arg#*=}" ;;
    --output-dir=*) output_dir="${arg#*=}" ;;
    --test-filter=*) test_filter="${arg#*=}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: ${arg}" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${repo_root}" || -z "${output_dir}" || -z "${test_filter}" ]]; then
  usage >&2
  exit 2
fi

repo_root="$(realpath "${repo_root}")"
if [[ "${build_dir}" != /* ]]; then
  build_dir="${repo_root}/${build_dir}"
fi
build_dir="$(realpath -m "${build_dir}")"
output_dir="$(realpath -m "${output_dir}")"

coverage_script="${repo_root}/qcom/scripts/linux/generate_coverage.sh"
test_binary="${build_dir}/${config}/onnxruntime_provider_test"

[[ -x "${coverage_script}" ]] || { echo "Coverage script not executable: ${coverage_script}" >&2; exit 1; }
[[ -x "${test_binary}" ]] || { echo "Provider test binary not executable: ${test_binary}" >&2; exit 1; }
if ! find "${build_dir}" -name '*.gcno' -print -quit | grep -q .; then
  echo "No .gcno files found under ${build_dir}; run coverage_build_linux_x86_64 first." >&2
  exit 1
fi

mkdir -p "${output_dir}"
# The repository collector tolerates lcov reset errors. Enforce an independent
# clean baseline here; preserve compile-time .gcno notes for incremental reuse.
echo "Clearing runtime coverage counters under ${build_dir}"
if ! find "${build_dir}" -type f -name '*.gcda' -delete; then
  echo "Failed to clear coverage counters; refusing to run tests." >&2
  exit 1
fi
if ! remaining_gcda=$(find "${build_dir}" -name '*.gcda' -print -quit); then
  echo "Failed to verify counter cleanup; refusing to run tests." >&2
  exit 1
fi
if [[ -n "${remaining_gcda}" ]]; then
  echo "Coverage counters remain; stop other writers before collecting." >&2
  exit 1
fi
exec bash "${coverage_script}" \
  "--build-dir=${build_dir}" \
  "--config=${config}" \
  "--output-dir=${output_dir}" \
  "--test-filter=${test_filter}"
