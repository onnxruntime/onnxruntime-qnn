# QNN EP UDO Sample: MyAdd

End-to-end reference showing how to run an ONNX model with a QNN
User-Defined Operation (UDO) through the ORT QNN Execution Provider.

**Op**: `MyAdd` (`domain="example"`) — computes `output = input + constant`.
**Backends demonstrated**: QNN HTP x86 simulator (QDQ uint8), and on-device HTP (arm64).

---

## Directory contents

| File | Purpose |
|------|---------|
| `gen_myadd_model.py` | Generate `myadd_qdq.onnx` (HTP) |
| `gen_myadd_test_data.py` | Generate `onnxruntime_plugin_ep_onnx_test` protobuf inputs and references for on-device HTP |
| `run_udo_sample.cc` | C++ standalone sample — HTP inference |
| `run_udo_sample.py` | Python sample — HTP mode |
| `build_op_package.sh` | Build `libQnnMyAddOpPackage.so` |

The sample uses the canonical MyAdd op-package source shared with the UDO unit
tests: `onnxruntime/test/providers/qnn/udo/` (`MyAddOpPackageHtp.xml`, `MyAddHTP.cpp`, and `HTP_Makefile`).
Run the commands from a repository checkout so `build_op_package.sh` can locate
those inputs.

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| QAIRT SDK | any version with `qnn-op-package-generator` | Set `QNN_SDK_ROOT=<sdk>/qairt/<version>` |
| LLVM | 21.1.8 | Set `LLVM_TOOL_DIR=<llvm>/LLVM-21.1.8-Linux-X64` |
| Hexagon SDK | 6.5.0.0 | HTP only; set `HEXAGON_SDK_ROOT=<hexagon>/6.5.0.0` |
| Python | **3.12** | Use 3.12 throughout. The op-package generator supports 3.10/3.12, but the Python sample needs a QNN-EP-compatible host ORT (≥ 1.24), and public PyPI `onnxruntime` has no cp310 wheels past 1.23.2 — too old for the plugin. On 3.12, `pip install onnxruntime` gets a compatible release. |
| onnx, numpy | any recent | `pip install onnx numpy` |
| ONNX Runtime C/C++ package | version ABI-compatible with the QNN EP build | Extract the released core ORT package and set `ORT_PREBUILT_ROOT`; it supplies public headers and `libonnxruntime.so`. |
| QNN EP build | this repo | Set `ORT_BUILD` to its Release directory. It supplies `libonnxruntime_providers_qnn.so` and the test binaries. |
| onnxruntime (Python) | ≥ 1.24 | In a Python 3.12 venv: `pip install onnxruntime`. QNN EP libraries come from the built `onnxruntime_qnn` wheel (`build/linux-x86_64/Release/dist/`). |

---

## Step 1 — Generate the ONNX model

```bash
cd qcom/samples/qnn_udo_myadd/
python3 gen_myadd_model.py --constant 2.0 --outdir .
# Produces: myadd_qdq.onnx
```

---

## Step 2 — Build the QNN op packages

```bash
export QNN_SDK_ROOT=/path/to/qairt/<version>
export LLVM_TOOL_DIR=/path/to/LLVM-21.1.8-Linux-X64
export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.5.0.0   # HTP only

./build_op_package.sh htp
# Produces:
#   artifacts/libQnnMyAddOpPackage.so   (QNN HTP op package)
```

The sample supports the HTP backend only.

---

## Step 3a — Run C++ sample

`run_udo_sample.cc` and the following commands target Linux only. They use
Linux shared-library names and `LD_LIBRARY_PATH`.

```bash
# Use a compatible released core ORT package for headers and libonnxruntime.so.
# The QNN EP build supplies the plugin.
ORT_BUILD=/path/to/qnn-ep/build/linux-x86_64/Release
ORT_PREBUILT_ROOT=/path/to/onnxruntime-linux-x64-<version>
ORT_HEADERS=${ORT_PREBUILT_ROOT}/include
ORT_LIB=${ORT_PREBUILT_ROOT}/lib

# This sample registers the QNN plugin by filename. Place a symlink beside the
# prebuilt libonnxruntime.so so ORT can resolve the plugin. Do not replace an
# existing plugin in a packaged deployment.
ln -s ${ORT_BUILD}/libonnxruntime_providers_qnn.so \
    ${ORT_LIB}/libonnxruntime_providers_qnn.so

g++ -std=c++17 run_udo_sample.cc \
    -I${ORT_HEADERS} \
    -L${ORT_LIB} -lonnxruntime \
    -Wl,-rpath,${ORT_LIB} \
    -o run_udo_sample

# Set env var so the QNN EP factory registers the custom-op domain automatically
export ORT_QNN_CUSTOM_OP_DOMAINS="example:MyAdd"

# HTP backend (libQnnHtp.so must be on LD_LIBRARY_PATH)
LD_LIBRARY_PATH=${QNN_SDK_ROOT}/lib/x86_64-linux-clang:${ORT_LIB}:${LD_LIBRARY_PATH} \
    ./run_udo_sample htp myadd_qdq.onnx artifacts/libQnnMyAddOpPackage.so
```

Expected output (HTP):
```
=== QNN HTP backend ===
Max absolute error vs (input + 2.0): ...  (QDQ tol: 0.0314)
PASS
```

The HTP sample permits two output-quantization steps over `[0, 4]`, so its
tolerance is `2 × (4/255) ≈ 0.0314`.

### Unit tests

```bash
${ORT_BUILD}/onnxruntime_provider_test --gtest_filter="*UDO_Op_MyAdd*"
```

The HTP fixture tests cover manual and automatic domains, invalid package paths,
missing domains, context generation/loading, and mixed graphs. Package lookup
checks `ORT_QNN_UDO_OP_PACKAGE_DIR`, `custom_op/op_packages/htp` beside the test
executable. Both producers use `libQnnMyAddOpPackage.so`. Missing packages fail when the fixture
was enabled by CMake; otherwise the JIT tests skip. CMake selects a Python 3.10/3.12 generator independently of the wheel target
and requires its fixture at runtime; the package build can be disabled explicitly.

The Linux CMake build produces
`custom_op/op_packages/htp/libQnnMyAddOpPackage.so` beside the executable, plus
`custom_op/op_packages/htp/hexagon-v<arch>/libQnnMyAddOpPackage.so` for v73, v75,
v79, and v81. The DSP targets use Hexagon tools on Linux and require no Android
build or NDK. The
standalone build script produces `artifacts/libQnnMyAddOpPackage.so`, which
can be selected with the package-directory override.

The unit tests generate and reload contexts within each run, including mixed
QNN/CPU graphs. Archive production also generates reusable v73, v75, v79, and v81 contexts
on Linux x86_64 and validates their consumption in separate processes. These
contexts ship with both Linux and Android test archives. Only Windows ARM64
AOT consumption and signing remain conditional on the
[opt-in WoS spike](../../scripts/all/custom_op/README.md#opt-in-windows-arm64-spike).

### Packaged JIT and AOT tests

```bash
python qcom/build_and_test.py --config Release --target-py-version None archive_ort_linux_x86_64
```

Archive mode runs `qcom/scripts/all/prepare_custom_op.py` with the build's
provider tests and QAIRT SDK. `custom_op/contexts/73` uses `soc_model=60`,
`htp_arch=73`, `vtcm_mb=8`; `custom_op/contexts/81` uses `soc_model=87`,
`htp_arch=81`, `vtcm_mb=8`. Android QDC targets additionally use v75
(`soc_model=57`) and v79 (`soc_model=69`), with `vtcm_mb=8`. The target definitions live in
`qcom/scripts/all/custom_op_targets.json`. Each directory contains the source
QDQ model, EPContext model, external context binary, and target metadata.

From the unpacked archive, run:

```bash
sh build/linux-x86_64/Release/custom_op/run_custom_op_tests.sh
```

The script checks JIT, loads the packaged contexts without the custom-domain
environment variable, and generates and reloads independent native contexts.
Failed or skipped tests fail the script. No Python, op-package generator, LLVM,
or Hexagon SDK is needed on the test host. The Linux runner calls it automatically.

For Android archive production, first build a native Linux producer with the
same SDK, then enable the Android packages:

```bash
python qcom/build_and_test.py --config Release --target-py-version None build_ort_linux_x86_64
ORT_QNN_BUILD_UDO_OP_PACKAGES=ON python qcom/build_and_test.py --config Release archive_ort_android_aarch64
```

`ORT_QNN_UDO_HOST_BUILD` selects another native producer directory, for example
an Ubuntu-labelled build. The producer SDK must match the destination SDK.
Android CI runs the same build sequence and invokes the packaged script through
a filtered Appium case, independently of the full provider-test suite exclusion.
Deploy the archive and run `sh custom_op/run_custom_op_tests.sh` beside the
Android provider test executable. It loads the Linux-generated context for the
device DSP architecture, then tests native AOT generation and consumption.
Pure EPContext consumption registers only the DSP package; JIT and native
context generation register the host and DSP halves.

---

## Android aarch64 JIT unit tests

Android developer builds remain opt-in; Android CI enables the packages:

```bash
ORT_QNN_BUILD_UDO_OP_PACKAGES=ON python qcom/build_and_test.py --config Release build_ort_android_aarch64
```
CMake produces both halves of the HTP package beside the test executable:

- `custom_op/op_packages/htp/libQnnMyAddOpPackage.so`: ARM64 preparation library (`:CPU`).
- `custom_op/op_packages/htp/hexagon-v<arch>/libQnnMyAddOpPackage.so`: Hexagon execution libraries (`:HTP`) for v73, v75, v79, and v81.

The target definitions in `qcom/scripts/all/custom_op_targets.json` select the
DSP architectures to build and contexts to generate. The tests query the
actual device architecture and select its matching package subdirectory.
The archive script records the device target in `custom_op_device_target.txt`
and selects the corresponding packaged context. Missing device artifacts fail
with the searched paths. `ORT_QNN_UDO_OP_PACKAGE_DIR` overrides the root containing
the host library and its `hexagon-v<arch>/` DSP subdirectories. Both halves
belong to the `MyAdd` HTP package.

Deploy the test executable, ORT/QNN EP libraries, and the entire `custom_op`
directory. Also deploy the matching QAIRT Android `libQnnHtp.so`,
`libQnnHtpPrepare.so`, `libQnnSystem.so`, architecture-specific stub, and DSP skel
with its catalog. Add the Android libraries to `LD_LIBRARY_PATH` and the DSP
library directories to `ADSP_LIBRARY_PATH`.

Run `./onnxruntime_provider_test --gtest_filter='*UDO_Op_MyAdd*'`.
The filtered Custom Op tests cover graph
preparation, inference, domain registration, negative cases, and context round trips.
Android aarch64 JIT and V81 context round trips were manually validated with QAIRT 2.52;
the packaged JIT and AOT script is included in the Android CI test plan.

---

## Step 3b — Run Python sample

```bash
# Path to the onnxruntime-qnn package directory (ships libonnxruntime_providers_qnn.so
# and all QNN backend libs: libQnnCpu.so, libQnnHtp.so, etc.)
QNN_PKG=$(python3 -c "import onnxruntime_qnn, os; print(os.path.dirname(onnxruntime_qnn.__file__))")
ORT_LIB=$(python3 -c "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))")

# Set env var so the QNN EP factory registers the custom-op domain automatically
export ORT_QNN_CUSTOM_OP_DOMAINS="example:MyAdd"

# HTP backend (libQnnHtp.so is bundled in QNN_PKG)
LD_LIBRARY_PATH=${QNN_PKG}:${ORT_LIB}:${LD_LIBRARY_PATH} \
python3 run_udo_sample.py htp myadd_qdq.onnx \
    --op-package artifacts/libQnnMyAddOpPackage.so \
    --qnn-ep-lib ${QNN_PKG}/libonnxruntime_providers_qnn.so
```

---

## Step 4 — On-device HTP (arm64)

`build_op_package.sh` targets the x86 simulator only.  On-device HTP requires
**two** separately-built op-package halves (the aarch64-android registration lib
and the hexagon-vNN DSP skel), plus the correct test runner.

### 4a — Build both op-package halves for the device arch

Set `HEXAGON_VER` to an HTP target compatible with the device and QAIRT runtime
(obtain a supported target from the verbose-log line `Setting libnative architecture
to vNN`, or from the SoC datasheet). The QAIRT SDK must ship
`lib/hexagon-v${HEXAGON_VER}`. A runtime may select a higher native architecture
while executing a compatible lower-target package, so the two values need not be
identical.

```bash
REPO_ROOT=$(git rev-parse --show-toplevel)
OP_PACKAGE_DIR=${REPO_ROOT}/onnxruntime/test/providers/qnn/udo
export DEVICE_SERIAL=<adb-serial>          # from `adb devices`
export HEXAGON_VER=75                      # e.g. 75, 79, 81 — must be device/runtime-compatible
export QNN_SDK_ROOT=<qairt-sdk>
export HEXAGON_SDK_ROOT=<hexagon-sdk>/6.5.0.0
export LLVM_TOOL_DIR=<llvm>/LLVM-21.1.8-Linux-X64

BUILD=/tmp/udo_arm64
rm -rf "${BUILD}"
PYTHONPATH=${QNN_SDK_ROOT}/lib/python \
python3 ${QNN_SDK_ROOT}/bin/x86_64-linux-clang/qnn-op-package-generator \
    -p ${OP_PACKAGE_DIR}/MyAddOpPackageHtp.xml -o "${BUILD}"
cp ${OP_PACKAGE_DIR}/MyAddHTP.cpp "${BUILD}/MyAddOpPackage/src/ops/MyAdd.cpp"
cp ${OP_PACKAGE_DIR}/HTP_Makefile "${BUILD}/MyAddOpPackage/Makefile"

env QNN_SDK_ROOT="${QNN_SDK_ROOT}" HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT}" \
    PATH="${LLVM_TOOL_DIR}/bin:${PATH}" \
    make -C "${BUILD}/MyAddOpPackage" \
    "X86_CXX=${LLVM_TOOL_DIR}/bin/clang++ -stdlib=libc++" \
    htp_aarch64 htp_v${HEXAGON_VER}
# Outputs:
#   ARM lib : ${BUILD}/MyAddOpPackage/libs/aarch64-android/libQnnMyAddOpPackage.so
#   DSP skel: ${BUILD}/MyAddOpPackage/build/hexagon-v${HEXAGON_VER}/libQnnMyAddOpPackage.so
```

### 4b — Sign the DSP skel (if required)

If the device's process domain requires skel signing, sign the DSP skel before
deployment. Refer to the QAIRT SDK signing documentation.

### 4c — Deploy artifacts

Deploy the ARM lib at the top level of `${DEVICE_DIR}` and the DSP skel into a
separate `${DSP_DIR}` under the **exact same filename**. The test runner consumes
an `onnxruntime_plugin_ep_onnx_test` test-case directory (`model.onnx` + `test_data_set_0/`) and treats
subdirectories under that root as test cases, so `${DSP_DIR}` must be separate.

```bash
DEVICE_DIR=/data/local/tmp/udo_test       # model/test-data root consumed by the runner
DSP_DIR=/data/local/tmp/udo_test_dsp      # keep outside DEVICE_DIR
ORT_ARM64_BUILD=/path/to/build/android-aarch64/Release

adb -s ${DEVICE_SERIAL} shell "rm -rf ${DEVICE_DIR} ${DSP_DIR}; mkdir -p ${DEVICE_DIR}/test_data_set_0 ${DSP_DIR}"

# ORT arm64 binaries + libs
adb -s ${DEVICE_SERIAL} push ${ORT_ARM64_BUILD}/onnxruntime_plugin_ep_onnx_test ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${ORT_ARM64_BUILD}/libonnxruntime.so               ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${ORT_ARM64_BUILD}/libonnxruntime_providers_qnn.so ${DEVICE_DIR}/

# QNN aarch64-android backend libs + device-arch skel/stub
adb -s ${DEVICE_SERIAL} push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtp.so              ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpPrepare.so       ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnSystem.so           ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpV${HEXAGON_VER}Stub.so  ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${QNN_SDK_ROOT}/lib/hexagon-v${HEXAGON_VER}/unsigned/libQnnHtpV${HEXAGON_VER}Skel.so ${DEVICE_DIR}/

# MyAdd op package: ARM lib at top level, DSP skel outside the runner root.
# The runner treats subdirectories under DEVICE_DIR as test cases, so do not use DEVICE_DIR/dsp.
adb -s ${DEVICE_SERIAL} push ${BUILD}/MyAddOpPackage/libs/aarch64-android/libQnnMyAddOpPackage.so          ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push ${BUILD}/MyAddOpPackage/build/hexagon-v${HEXAGON_VER}/libQnnMyAddOpPackage.so ${DSP_DIR}/

# Model + deterministic test data (float reference = input + 2.0)
TC=/tmp/udo_qdq_testcase
rm -rf "${TC}"
mkdir -p "${TC}"
cp myadd_qdq.onnx "${TC}/model.onnx"
python3 gen_myadd_test_data.py --constant 2.0 --outdir "${TC}"
adb -s ${DEVICE_SERIAL} push "${TC}/model.onnx"               ${DEVICE_DIR}/
adb -s ${DEVICE_SERIAL} push "${TC}/test_data_set_0/."        ${DEVICE_DIR}/test_data_set_0/
```

### 4d — Run on device (host and skel op-package registration)

On-device HTP requires the op package registered for **both** processors in one
comma-separated `op_packages` string:

- **Host entry (`:CPU`)** — absolute path to the aarch64-android lib, target `:CPU`
  (ARM-side graph prepare)
- **HTP entry** — **bare filename** of the DSP skel, target `:HTP`
  (NSP kernel execution; resolved via `ADSP_LIBRARY_PATH`)

> Supplying only one half fails: `:CPU` alone → `INVALID_HANDLE (6001)` at
> execute (no DSP kernel registered); `:HTP` alone → `Could not find an
> implementation for MyAdd` at model load. The skel target must be compatible
> with the device/runtime; an incompatible skel can finalize at the host API but
> fail on the DSP.

```bash
DEVICE_DIR=/data/local/tmp/udo_test
DSP_DIR=/data/local/tmp/udo_test_dsp
adb -s ${DEVICE_SERIAL} shell "cd ${DEVICE_DIR} && \
  LD_LIBRARY_PATH=${DEVICE_DIR} \
  ADSP_LIBRARY_PATH='${DSP_DIR};${DEVICE_DIR};/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp' \
  ORT_QNN_CUSTOM_OP_DOMAINS=example:MyAdd \
  ./onnxruntime_plugin_ep_onnx_test \
    --plugin_ep_libs 'QNNExecutionProvider|${DEVICE_DIR}/libonnxruntime_providers_qnn.so' \
    --plugin_eps 'QNNExecutionProvider' \
    --plugin_ep_options 'backend_type|htp offload_graph_io_quantization|0 op_packages|MyAdd:${DEVICE_DIR}/libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:CPU,MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP' \
    -a 0.04 -t 0.02 -j 1 \
    ${DEVICE_DIR}"
```

`ORT_QNN_CUSTOM_OP_DOMAINS=example:MyAdd` registers the ONNX custom-op schema at
factory-load time (same mechanism as Steps 3a/3b).

Expected output: `Succeeded: 1`. The QDQ output is checked against the float
reference with `-a 0.04 -t 0.02`; two quantization steps over `[0, 4]` are
about `0.0314`.

---

## Step 5 — EPContext binary on-device (arm64)

This step reuses the deployment from Step 4, including both op-package halves.
Context generation requires the custom-op schema; inference from the generated
context model intentionally does not. Keep context artifacts outside
`${DEVICE_DIR}`: the runner discovers every `.onnx` and subdirectory in that
directory as a model/test case.

```bash
# Generate an external context ONNX + .bin. Keep ORT_QNN_CUSTOM_OP_DOMAINS for this source-model run.
CONTEXT_DIR=/data/local/tmp/udo_context
DSP_DIR=/data/local/tmp/udo_test_dsp
adb -s ${DEVICE_SERIAL} shell "rm -rf ${CONTEXT_DIR}; mkdir -p ${CONTEXT_DIR}"
adb -s ${DEVICE_SERIAL} shell "cd ${DEVICE_DIR} && \
  LD_LIBRARY_PATH=${DEVICE_DIR} \
  ADSP_LIBRARY_PATH='${DSP_DIR};${DEVICE_DIR};/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp' \
  ORT_QNN_CUSTOM_OP_DOMAINS=example:MyAdd \
  ./onnxruntime_plugin_ep_onnx_test -b \
    -C 'ep.context_enable|1 ep.context_file_path|${CONTEXT_DIR}/myadd_ctx.onnx' \
    --plugin_ep_libs 'QNNExecutionProvider|${DEVICE_DIR}/libonnxruntime_providers_qnn.so' \
    --plugin_eps 'QNNExecutionProvider' \
    --plugin_ep_options 'backend_type|htp offload_graph_io_quantization|0 op_packages|MyAdd:${DEVICE_DIR}/libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:CPU,MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP' \
    -a 0.04 -t 0.02 -j 1 ${DEVICE_DIR}"

adb -s ${DEVICE_SERIAL} shell "ls -lh ${CONTEXT_DIR}/myadd_ctx.onnx ${CONTEXT_DIR}/*.bin"

# Run the context model. Copy both artifacts so its relative .bin reference resolves.
# Do NOT set ORT_QNN_CUSTOM_OP_DOMAINS here.
adb -s ${DEVICE_SERIAL} shell "cp ${CONTEXT_DIR}/myadd_ctx.onnx ${DEVICE_DIR}/model.onnx && cp ${CONTEXT_DIR}/*.bin ${DEVICE_DIR}/"
adb -s ${DEVICE_SERIAL} shell "cd ${DEVICE_DIR} && \
  LD_LIBRARY_PATH=${DEVICE_DIR} \
  ADSP_LIBRARY_PATH='${DSP_DIR};${DEVICE_DIR};/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp' \
  ./onnxruntime_plugin_ep_onnx_test \
    --plugin_ep_libs 'QNNExecutionProvider|${DEVICE_DIR}/libonnxruntime_providers_qnn.so' \
    --plugin_eps 'QNNExecutionProvider' \
    --plugin_ep_options 'backend_type|htp offload_graph_io_quantization|0 op_packages|MyAdd:${DEVICE_DIR}/libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:CPU,MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP' \
    -a 0.04 -t 0.02 -j 1 ${DEVICE_DIR}"
```

Expected output: `Succeeded: 1` for both runs. The generated `.onnx` and `.bin`
must be non-empty. The context run still needs both `op_packages` entries, but
must succeed without `ORT_QNN_CUSTOM_OP_DOMAINS`.

---

## Cross-reference

- Unit test (C++ gtest): `onnxruntime/test/providers/qnn/udo_op_test.cc`
- Build automation: `cmake/onnxruntime_unittests_udo.cmake`
- ORT QNN EP documentation: `docs/execution_providers/QNN-ExecutionProvider.md` §"QNN User-Defined Operation"

The Windows spike uses independent `73:60:8` and `81:88:8` producer profiles.
Native Linux archiving generates these under `custom_op/windows/contexts/`;
Windows staging consumes them while preserving the Android/Linux V81 SoC 87
profile in `custom_op/contexts/`.

Windows Custom Op validation is an opt-in manual QA test using the staged
artifact package and standalone runner. Required per-PR CI does not depend on
Windows Custom Op device availability or a Linux-to-Windows artifact handoff.
The build owner prepares the package; QA runs it without producer tools.
