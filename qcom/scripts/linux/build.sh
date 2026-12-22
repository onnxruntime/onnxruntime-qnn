#!/usr/bin/env bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

REPO_ROOT=$(git rev-parse --show-toplevel)

source "${REPO_ROOT}/qcom/scripts/linux/common.sh"
source "${REPO_ROOT}/qcom/scripts/linux/tools.sh"

set_strict_mode

function update_needed() {
  if [ ! -f "${1}/build.ninja" ]; then
    log_debug "${1}/build.ninja does not exist"
    echo "1"
  elif [ ! -f "${qairt_sdk_file_path}" ]; then
    log_debug "No record of previous QAIRT SDK"
    echo "1"
  elif [ "$(cat "${qairt_sdk_file_path}")" != "${2}" ]; then
    log_debug "New QAIRT SDK detected"
    echo "1"
  elif [ ! -f "${qnn_build_mode_file_path}" ]; then
    log_debug "No record of previous QNN build mode"
    echo "1"
  elif [ "$(cat "${qnn_build_mode_file_path}")" != "${3}" ]; then
    log_debug "QNN coverage/internal-symbol build mode changed"
    echo "1"
  elif [ ! -f "${ort_build_identity_file_path}" ] || [ "$(cat "${ort_build_identity_file_path}")" != "${4}" ]; then
    log_debug "ORT SDK or test-assets configuration changed"
    echo "1"
  else
    log_debug "No update needed"
  fi
}

function save_qairt_sdk_path() {
  echo "${1}" > "${qairt_sdk_file_path}"
}

function save_qnn_build_mode() {
  echo "${1}" > "${qnn_build_mode_file_path}"
}

config="Release"
qairt_sdk_root=
ort_prebuilt_root=
qnn_arch_abi=
target_py_version=
use_cache=1
warnings_as_errors=1
build_java=
build_archive=
enable_coverage=
enable_qnn_internal_test_symbols=
enable_asan=
build_dir_suffix=
cross_compile=
for i in "$@"; do
  case $i in
    --build-archive)
      build_archive=1
      shift
      ;;
    --enable-asan)
      enable_asan=1
      shift
      ;;
    --config=*)
      config="${i#*=}"
      shift
      ;;
    --mode=*)
      mode="${i#*=}"
      shift
      ;;
    --no-use-cache)
      use_cache=
      shift
      ;;
    --no-warnings-as-errors)
      warnings_as_errors=
      shift
      ;;
    --build-java)
      build_java=1
      shift
      ;;
    --enable-coverage)
      enable_coverage=1
      shift
      ;;
    --enable-qnn-internal-test-symbols)
      enable_qnn_internal_test_symbols=1
      shift
      ;;
    --build-dir-suffix=*)
      build_dir_suffix="${i#*=}"
      shift
      ;;
    --cross-compile)
      cross_compile=1
      shift
      ;;
    --ort-home=*)
      ort_prebuilt_root="${i#*=}"
      shift
      ;;
    --qairt-sdk-root=*)
      qairt_sdk_root="${i#*=}"
      shift
      ;;
    --qnn-arch-abi=*)
      qnn_arch_abi="${i#*=}"
      shift
      ;;
    --target-arch=*)
      target_arch="${i#*=}"
      shift
      ;;
    --target-platform=*)
      target_platform="${i#*=}"
      shift
      ;;
    --target-py-version=*)
      target_py_version="${i#*=}"
      shift
      ;;
    *)
      die "Unknown option: $i"
      ;;
  esac
done

cmake_generator="Ninja"

if [ -n "${build_dir_suffix}" ] && [[ ! "${build_dir_suffix}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  die "Invalid --build-dir-suffix: ${build_dir_suffix}"
fi

coverage_cmake_value=OFF
if [ -n "${enable_coverage}" ]; then
  coverage_cmake_value=ON
fi
internal_symbols_cmake_value=OFF
# Preserve the existing coverage-build contract: coverage includes the QNN EP
# component, snapshot, and accuracy tiers that require internal-symbol access.
if [ -n "${enable_coverage}" ] || [ -n "${enable_qnn_internal_test_symbols}" ]; then
  internal_symbols_cmake_value=ON
fi
build_udo_packages=OFF
if [[ "${target_platform}" == "linux" &&
      ( "${target_arch}" == "x86_64" || "${target_arch}" == "x86_64_ubuntu_22_04" ) ]]; then
  build_udo_packages=ON
fi
build_udo_packages="${ORT_QNN_BUILD_UDO_OP_PACKAGES:-${build_udo_packages}}"
if [[ "${build_udo_packages}" != "ON" && "${build_udo_packages}" != "OFF" ]]; then
  die "ORT_QNN_BUILD_UDO_OP_PACKAGES must be ON or OFF"
fi
if [[ "${target_platform}" == "linux" && "${target_arch}" == aarch64* ]]; then
  # ARM64 consumes prebuilt contexts; it never builds the host generator.
  build_udo_packages=OFF
fi
udo_generator_python="$(command -v python)"
qnn_build_mode="coverage=${coverage_cmake_value};internal_symbols=${internal_symbols_cmake_value};udo=${build_udo_packages}"

build_root="${REPO_ROOT}/build"
build_dir_name="${target_platform}-${target_arch}"
if [ -n "${build_dir_suffix}" ]; then
  build_dir_name+="-${build_dir_suffix}"
fi
build_dir="${build_root}/${build_dir_name}"

qairt_sdk_file_path="${build_dir}/qairt-sdk-path-${config}.txt"
qairt_sdk_identity_file_path="${build_dir}/qairt-sdk-identity-${config}.json"
# build.py reruns CMake only when --update is provided. Track the resolved mode
# so switching coverage/internal-symbol settings cannot reuse a stale CMake cache.
qnn_build_mode_file_path="${build_dir}/qnn-build-mode-${config}.txt"
ort_build_identity_file_path="${build_dir}/ort-build-identity-${config}.txt"
ort_test_assets_root="${ORT_TEST_ASSETS_ROOT:-}"
ort_build_identity=$(python "${REPO_ROOT}/qcom/scripts/all/ort_build_identity.py" \
  --sdk="${ort_prebuilt_root}" --assets="${ort_test_assets_root}")

if [ -z "${qairt_sdk_root}" ]; then
    qairt_sdk_root="$(get_qairt_contentdir)"
fi

cmake_bindir="$(get_cmake_bindir)"
# Download package-only toolchains only for an enabled fixture build.
export ORT_BUILD_TOOLS_PATH="$(get_tools_dir)"
PATH="${cmake_bindir}:$(get_ninja_bindir):${PATH}"
if [[ "${build_udo_packages}" == "ON" ]]; then
  llvm_contentdir="$(get_llvm_contentdir)"
  get_hexagon_sdk_contentdir > /dev/null
  PATH="${llvm_contentdir}/bin:${PATH}"
fi

sdk_build_matches=
if python "${REPO_ROOT}/qcom/scripts/all/qairt_sdk_identity.py" \
    --sdk "${qairt_sdk_root}" --check-build "${build_dir}/${config}" > /dev/null 2>&1; then
  sdk_build_matches=1
fi

# Runtime copies run at POST_BUILD, and package generators may have unchanged
# headers. A new SDK identity therefore requires fresh outputs, not just CMake.
if [[ "${mode}" == "build" && -z "${sdk_build_matches}" ]]; then
  rm -rf "${build_dir}/${config}"
  rm -f "${qairt_sdk_identity_file_path}"
fi
mkdir -p "${build_dir}/${config}"

# SDK cleanup removes build.ninja, so decide whether to configure afterward.
build_is_dirty=
if [ "$(update_needed "${build_dir}/${config}" "${qairt_sdk_root}" "${qnn_build_mode}" "${ort_build_identity}")" ]; then
  build_is_dirty=1
fi

common_args=(--cmake_generator "${cmake_generator}" \
             --config "${config}" \
             --parallel \
             --build_dir "${build_dir}" \
)
# Pass empty values too, to clear inputs cached by a previous configuration.
common_args+=(--cmake_extra_defines
              "onnxruntime_ORT_HOME:PATH=${ort_prebuilt_root}"
              "onnxruntime_ORT_TEST_ASSETS_HOME:PATH=${ort_test_assets_root}")

common_args+=(--cmake_extra_defines "onnxruntime_QNN_BUILD_UDO_OP_PACKAGES:BOOL=${build_udo_packages}"
              "onnxruntime_QNN_UDO_GENERATOR_PYTHON:FILEPATH=${udo_generator_python}")

if [ -n "${qnn_arch_abi}" ]; then
  common_args+=(--cmake_extra_defines "QNN_ARCH_ABI=${qnn_arch_abi}")
fi

if [ -n "${target_py_version}" ]; then
  common_args+=(--build_wheel)

  build_venv="${build_dir}/venv-${target_py_version}"
  if [ ! -d "${build_venv}" ]; then
    log_debug "Creating venv for build in ${build_venv}"
    if command -v uv >/dev/null 2>&1; then
      uv venv --seed --python "${target_py_version}" "${build_venv}"
    elif command -v "python${target_py_version}" >/dev/null 2>&1; then
      "python${target_py_version}" -m venv "${build_venv}"
    else
      log_info "Neither uv nor python${target_py_version} found; bootstrapping uv into ${build_dir}/_uv_bootstrap."
      uv_bootstrap_dir="${build_dir}/_uv_bootstrap"
      python3 -m pip install --quiet --target="${uv_bootstrap_dir}" -r "${REPO_ROOT}/uv-requirements.txt"
      # Prefer the console-script binary; fall back to module form if the wheel didn't ship one.
      if [ -x "${uv_bootstrap_dir}/bin/uv" ]; then
        "${uv_bootstrap_dir}/bin/uv" venv --seed --python "${target_py_version}" "${build_venv}"
      else
        PYTHONPATH="${uv_bootstrap_dir}" python3 -m uv venv --seed --python "${target_py_version}" "${build_venv}"
      fi
    fi
  fi

  bash -c ". ${build_venv}/bin/activate && pip install -r ${REPO_ROOT}/uv-requirements.txt"
  bash -c ". ${build_venv}/bin/activate && uv pip install -r ${REPO_ROOT}/tools/ci_build/github/linux/python/requirements.txt"

  python_for_build="${build_venv}/bin/python"

  log_info "Building wheel using ${python_for_build}."
else
  python_for_build=python
fi

if [ -n "${use_cache}" ]; then
  common_args+=("--use_cache")
  PATH="$(get_ccache_bindir):${PATH}"
fi

if [ -z "${warnings_as_errors}" ]; then
  common_args+=("--compile_no_warning_as_error")
fi

action_args=()
make_test_archive=
run_tests=
test_runner=

case "${target_platform}" in
  linux)
    qnn_args=(--use_qnn --qnn_home "${qairt_sdk_root}")
    if [ -n "${ort_prebuilt_root}" ]; then
      qnn_args+=("--ort_home")
      qnn_args+=("${ort_prebuilt_root}")
    fi
    platform_args=(--build_shared_lib --cmake_extra_defines CMAKE_BUILD_RPATH_USE_ORIGIN:BOOL=TRUE)

    test_runner="${REPO_ROOT}/qcom/scripts/linux/run_tests.sh"

    case "${mode}" in
      build)
        action_args+=("--build")
        if [ -n "${build_is_dirty}" ]; then
          action_args+=("--update")
        fi
        if [ "${target_arch}" == "aarch64_oe_gcc11_2" ]; then
          toolchain_root="$(get_linux_oe_gcc112_toolchain_root)"
          toolchain_cmake="${REPO_ROOT}/qcom/scripts/linux/linux-aarch64-gcc11.toolchain.cmake"

          # We need $toolchain_root from the toolchain.cmake, but the toolchain.cmake is sometimes
          # evaluated without the project's CMakeCache.txt entries. Pass it through the environment :-/
          export ORT_BUILD_LINUX_TOOLCHAIN_ROOT="${toolchain_root}"

          platform_args+=(--cmake_extra_defines
                          CMAKE_TOOLCHAIN_FILE:FILEPATH="${toolchain_cmake}"
                          ARM64:BOOL=TRUE)
        # --cross-compile is the preferred trigger for this branch; the
        # ORT_BUILD_LINUX_TOOLCHAIN_ROOT check is retained for compatibility
        # with callers that set the env var directly without using build_and_test.py.
        elif [ -n "${ORT_BUILD_LINUX_TOOLCHAIN_ROOT:-}" ] || [ -n "${cross_compile}" ]; then
          if [ -z "${ORT_BUILD_LINUX_TOOLCHAIN_ROOT:-}" ] || [ ! -d "${ORT_BUILD_LINUX_TOOLCHAIN_ROOT}" ]; then
            export ORT_BUILD_LINUX_TOOLCHAIN_ROOT="$(get_linux_oe_gcc112_toolchain_root)"
          fi
          toolchain_cmake="${REPO_ROOT}/qcom/scripts/linux/linux-aarch64-gcc11.toolchain.cmake"
          # Force cmake reconfiguration: the compiler and generator differ from any
          # native aarch64 cache that may exist in the same build directory.
          action_args+=("--update")
          platform_args+=(--cmake_extra_defines
                          CMAKE_TOOLCHAIN_FILE:FILEPATH="${toolchain_cmake}"
                          CMAKE_MAKE_PROGRAM:FILEPATH="$(get_ninja_bindir)/ninja"
                          ARM64:BOOL=TRUE)
          # Signal to build.py which platform tag to stamp on the wheel.
          if [ "${target_arch}" = "aarch64_manylinux_2_34" ] && [ -n "${cross_compile}" ]; then
            export ORT_QNN_WHEEL_PLAT_NAME="manylinux_2_34_aarch64"
          fi
        fi
        ;;
      test)
        run_tests=1
        # Source-built binaries may come from a container or extracted archive.
        # Only prebuilt tests own SDK/assets regeneration in this process.
        if [ -n "${ort_prebuilt_root}" ]; then
          if [ -n "${build_is_dirty}" ]; then
            action_args+=("--update" "--build")
          elif [ -n "${ort_test_assets_root}" ]; then
            action_args+=("--build")
          fi
        fi
        ;;
      archive)
        make_test_archive=1
        ;;
      *)
        die "Invalid mode '${mode}'."
    esac
    ;;

  android)
    if [[ "${mode}" == "build" && -n "${build_is_dirty}" ]]; then
      # The ORT Android build doesn't seem to support --update, but our QNN root has changed
      # so we really want to re-run cmake. Blow away the build.
      log_debug "Build is dirty: blowing away ${build_dir}/${config}"
      rm -fr "${build_dir}/${config}"
    fi

    # JDK 21's jlink is not compatible with Android 34's core modules,
    # so Java 17 is used instead.
    # JAVA_HOME must be exported unconditionally (not just for --build-java) because
    # sdkmanager checks JAVA_HOME before PATH; a pre-existing JAVA_HOME pointing to
    # JDK < 17 causes the NDK install step to fail even when java17 is on PATH.
    PATH="$(get_java17_bindir):${PATH}"
    export JAVA_HOME="$(get_java17_contentdir)"
    if [ -n "${build_java}" ]; then
      export GRADLE_USER_HOME="${build_root}/gradle-home"
    fi

    if [ -n "${ANDROID_HOME:-}" -a -n "${ANDROID_NDK_HOME:-}" ]; then
      android_sdk_path="${ANDROID_HOME}"
      android_ndk_path="${ANDROID_NDK_HOME}"
    else
      android_sdk_path="$(get_android_sdk_root)"
      android_ndk_path="$(get_android_ndk_root)"
    fi

    qnn_args=(--use_qnn static_lib --qnn_home "${qairt_sdk_root}")
    if [ -n "${ort_prebuilt_root}" ]; then
      qnn_args+=("--ort_home")
      qnn_args+=("${ort_prebuilt_root}")
    fi
    platform_args=(--build_shared_lib \
                   --android_sdk_path "${android_sdk_path}" \
                   --android_ndk_path "${android_ndk_path}" \
                   --android_abi "arm64-v8a" \
                   --android_api "27")
    if [ -n "${build_java}" ]; then
      platform_args+=(--build_java)
    fi
    case "${mode}" in
      build)
        action_args+=("--android")
        ;;
      test)
        die "--mode=test not supported with --target_platform=${target_platform}."
        ;;
      archive)
        make_test_archive=1
        ;;
      *)
        die "Invalid mode '${mode}'."
    esac
    ;;
  *)
    die "Unknown target platform ${target_platform}."
esac

if [ "${ORT_BUILD_PRUNE_PACKAGES:-1}" == "1" ]; then
  clean_tools_dir
fi

# Whatever happens, blow away mirror to avoid it showing up in git; it's okay, it's
# very cheap to regenerate.
function scrub_mirror() {
  rm -fr "${REPO_ROOT}/mirror"
}
trap scrub_mirror EXIT

if [ -n "${make_test_archive}" ]; then
  archive_custom_op="${build_udo_packages}"
  if [[ "${target_platform}" == "linux" && "${target_arch}" == aarch64* ]]; then
    archive_custom_op="${ORT_QNN_BUILD_UDO_OP_PACKAGES:-ON}"
  fi
  if [[ "${build_udo_packages}" == "ON" ]]; then
    python "${REPO_ROOT}/qcom/scripts/all/custom_op/prepare_custom_op.py" \
      --build "${build_dir}/${config}" \
      --qairt-sdk "${qairt_sdk_root}"
    if [[ "${target_platform}" == "linux" ]]; then
      # Package Windows target metadata; generate contexts only during testing.
      python "${REPO_ROOT}/qcom/scripts/all/custom_op/prepare_custom_op.py" \
        --build "${build_dir}/${config}" --profile windows \
        --targets "${REPO_ROOT}/qcom/scripts/all/custom_op/custom_op_windows_targets.json" \
        --qairt-sdk "${qairt_sdk_root}"
    fi
  fi
  if [[ "${target_platform}" == "linux" && "${target_arch}" == aarch64* &&
        "${ORT_QNN_BUILD_UDO_OP_PACKAGES:-ON}" != "OFF" ]]; then
    udo_host_build="${ORT_QNN_UDO_HOST_BUILD:-${build_root}/custom-op-packages/${config}}"
    udo_runtime_abi="${qnn_arch_abi:-aarch64-oe-linux-gcc11.2}"
    python "${REPO_ROOT}/qcom/scripts/all/custom_op/prepare_custom_op.py" \
      --producer-package "${udo_host_build}/custom_op" \
      --build "${build_dir}/${config}" \
      --qairt-sdk "${qairt_sdk_root}" \
      --runtime-abi "${udo_runtime_abi}"
  fi
  echo "${archive_custom_op}" > "${build_dir}/${config}/custom_op_policy.txt"
  python "${REPO_ROOT}/qcom/scripts/all/archive_tests.py" \
    "--config=${config}" \
    "--target-platform=${build_dir_name}" \
    "--qairt-sdk-root=${qairt_sdk_root}"
else
  cd "${REPO_ROOT}"

  # This platform supports running tests on the host. Prep the build directory
  # to run with our ctest wrapper.
  if [ -n "${test_runner}" ]; then
    cp "${test_runner}" "${build_dir}/${config}/"
    cp "${cmake_bindir}/ctest" "${build_dir}/${config}/"
    cp "${REPO_ROOT}/qcom/scripts/all/python_test_files.txt" "${build_dir}/${config}/"
  fi

  if [ "${#action_args[@]}" -gt 0 ]; then

    fetch_deps_args=()
    if [ -n "${ort_prebuilt_root}" ]; then
      fetch_deps_args+=("--ort-home=${ort_prebuilt_root}")
    fi
    python "${REPO_ROOT}/qcom/scripts/all/fetch_cmake_deps.py" "${fetch_deps_args[@]}"

    package_args=()
    if [ -n "${build_archive}" ]; then
      log_info "Building archive asset."
      package_args+=(--build_archive_asset)
      # Pass the build target arch explicitly so pkg_assets._compute_archive_name()
      # uses the correct ISA rather than platform.machine() of the host runner.
      # This matters for cross-arch archive steps (e.g. aarch64_manylinux_2_34
      # archived natively on an x86_64 CI runner).
      package_args+=(--linux_target_arch "${target_arch}")
    fi
    if [ -n "${ORT_VERSION_SUFFIX:-}" ]; then
      package_args+=(--version_suffix "${ORT_VERSION_SUFFIX}")
    fi
    if [[ "${ORT_NIGHTLY_BUILD:-}" == "1" ]]; then
      package_args+=(--wheel_name_suffix "qcom_internal" --nightly_build)
    fi

    # Always set both values, including OFF, so a reused build directory cannot
    # retain a previous coverage or internal-symbol configuration from CMakeCache.
    common_args+=(--cmake_extra_defines
                  "ENABLE_COVERAGE:BOOL=${coverage_cmake_value}"
                  "onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS:BOOL=${internal_symbols_cmake_value}")

    if [ -n "${enable_asan}" ]; then
      common_args+=(--enable_address_sanitizer)
    fi

    # Reconfiguration may change the cache even if the subsequent build fails.
    # Keep the old mode invalid until the entire build succeeds.
    if [ -n "${build_is_dirty}" ]; then
      rm -f "${qnn_build_mode_file_path}" "${qairt_sdk_identity_file_path}" "${ort_build_identity_file_path}"
    fi

    "${python_for_build}" ${REPO_ROOT}/tools/ci_build/build.py \
      "${action_args[@]}" \
      "${common_args[@]}" \
      "${qnn_args[@]}" \
      "${platform_args[@]}" \
      "${package_args[@]}"

    # Record the resolved configuration only after CMake/build succeeds. A
    # failed reconfigure must be retried rather than treated as cache-valid.
    python "${REPO_ROOT}/qcom/scripts/all/qairt_sdk_identity.py" \
      --sdk "${qairt_sdk_root}" --output "${qairt_sdk_identity_file_path}"
    echo "${build_udo_packages}" > "${build_dir}/${config}/custom_op_policy.txt"
    if [ -n "${build_is_dirty}" ]; then
      save_qairt_sdk_path "${qairt_sdk_root}"
      save_qnn_build_mode "${qnn_build_mode}"
      printf '%s\n' "${ort_build_identity}" > "${ort_build_identity_file_path}"
    fi
  fi

  if [ -n "${run_tests}" ]; then
    # Fresh build -> test must schedule CustomOp AOT without an earlier archive.
    if [[ "${build_udo_packages}" == "ON" ]]; then
      python "${REPO_ROOT}/qcom/scripts/all/custom_op/prepare_custom_op.py" \
        --build "${build_dir}/${config}" \
        --qairt-sdk "${qairt_sdk_root}"
    fi
    cd "${build_dir}/${config}/"

    # Run tests using our ctest wrapper.
    log_info "-=-=-=- Running unit tests -=-=-=-=-"
    "./$(basename ${test_runner})" --python="${python_for_build}"
  fi
fi
