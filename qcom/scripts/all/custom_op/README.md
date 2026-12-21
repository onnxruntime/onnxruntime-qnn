# Packaged HTP CustomOp tests

Build and archive tasks package the CustomOp libraries, SDK identity, target
metadata and test runner. They do not execute provider tests or generate AOT
contexts. QA runs the packaged provider tests without Python, LLVM, the Hexagon
SDK or an op-package generator.

Run beside the provider test executable:

```sh
sh custom_op/run_custom_op_tests.sh
```

On Linux x86_64, the runner tests JIT and invokes the context-generation and
context-loading unit tests in separate processes for each packaged target.
On Android, it queries the device architecture, SoC and VTCM, then tests JIT,
native context generation and fresh-process loading for that device. Loading
leaves the custom domain unset and disables CPU fallback; Android registers
only the DSP execution package when loading the context.

Context models, external binaries and target metadata are test outputs under
`custom_op_contexts/<arch>/` beside the executable. Set
`ORT_QNN_UDO_CONTEXT_DIR` to select another output root. The generated directory
also records the package's SDK identity. Each generating invocation uses a
fresh staging directory and replaces the published target set only after all
scheduled generation/reload tests pass. Failed tests preserve the previous
outputs and identity; a successful Android run publishes only its device target.
The producer output root must be an actual directory or a new directory path.
Files and symbolic links are rejected before generation or publication. To use
an existing directory through a link, pass its resolved directory path.
Use a separate output root for each concurrently running producer.
Generated contexts are not included in build archives. Test reports remain beside the executable. Failed, skipped,
missing and zero-executed tests fail the runner.

`qcom/scripts/all/custom_op/custom_op_targets.json` owns the supported architecture set
and Linux simulator target tuples. CMake builds a DSP package for every listed
architecture; packaging includes the corresponding metadata. Android selects
its matching package and generates contexts using the actual device tuple.

## Native Linux ARM64 AOT

Linux ARM64 archives contain DSP custom packages and matching ARM64 QNN
runtime/stub/backend-skel libraries in `custom_op/runtime`. They contain no
host CustomOp package or pre-generated context. The device supplies its RPC
driver libraries.

Generate contexts by running the Linux x86_64 tests from a matching test
package. Transfer the resulting `custom_op_contexts/` directory beside the
ARM64 provider executable, then run:

```sh
ORT_QNN_UDO_REQUIRED_HTP_ARCH=73 sh custom_op/run_custom_op_tests.sh
```

The ARM64 runner queries the device, checks the SDK identity and exact
architecture/SoC/VTCM tuple, and runs the AOT-only loading unit test. It does
not execute JIT or generate a context. For another context root, set
`ORT_QNN_UDO_CONTEXT_DIR` on the device.

QDC's ordinary Linux cohort does not require CustomOp. To select its AOT lane,
supply an available supported device and the Linux x86 test outputs:

```sh
QDC_QLI_CUSTOM_OP_DEVICE_ID="supported-device-id" \
QDC_QLI_CUSTOM_OP_HTP_ARCH=73 \
ORT_QNN_UDO_CONTEXT_DIR="/path/to/custom_op_contexts" \
python qcom/build_and_test.py test_ort_qdc_linux_aarch64_oe_gcc11_2
```

QDC test preparation checks the context SDK against the device archive and
adds the selected context to the test payload. This happens during testing,
not build/archive. Local Appium runs require the same test outputs beside the
ARM64 executable and `custom_op_htp_arch` in the test configuration.

## Packaging

Successful builds record the QAIRT `sdk.yaml` fingerprint. Archive preparation
verifies that identity without relying on Docker-local paths. Build mode
refreshes outputs when the identity is missing or changes.

On x86_64 Linux builders, ARM64 archive tasks invoke `build_custom_op_packages`
to prepare the DSP package dependency automatically. This standalone task reuses
the CustomOp CMake target and builds the host registration library and DSP
libraries without configuring or compiling ORT or creating an x86 test archive:

```sh
python qcom/build_and_test.py build_custom_op_packages
```

Outputs are in `build/custom-op-packages/<config>/custom_op/`. Full Linux x86
ORT builds remain necessary for context generation and validation during tests.

On native ARM64 builders, `ORT_QNN_UDO_HOST_BUILD` selects an
unpacked SDK-matched Linux x86 package containing `custom_op/`. Neither path
runs tests during archiving.

QA repacking preserves CustomOp libraries and metadata beside the matching
executable and loader libraries. `custom_op_policy.txt` records ON/OFF; OFF
archives exclude stale CustomOp assets and remain usable for ordinary tests.
Windows hybrid AOT requires a signed Custom Op package, as described below.

Windows ARM64 packages require `msvcp140.dll`, `msvcp140_1.dll` and
`vcruntime140.dll`. Windows x64 additionally requires `vcruntime140_1.dll`;
repacking preserves that DLL on ARM64 when the target redist supplies it.

## Windows ARM64 hybrid AOT

Windows HTP Custom Op support remains conditional. This workflow tests only AOT
consumption on native Windows ARM64 with HTP V73 or V81. Windows JIT, graph
preparation, x64, ARM64EC, and ARM64X are outside its scope. Both V73 and V81
device runs must pass before the workflow establishes the planned Windows coverage.

Windows Custom Op validation is a manual QA acceptance test. Its artifact
preparation and device runs are independent of required per-PR CI: the build
owner obtains matching Linux and Windows outputs, stages the complete Windows
package, and delivers it to QA. The standalone runner executes when a device
is available. Linux host generation and packaging regression checks can run
without a Windows device. Windows Custom Op CI handoff and QDC integration
are deferred.

The context target format is `<htp_arch>:<soc_model>:<vtcm_mb>`. Windows
producer profiles use `73:60:8` and `81:88:8`: the V81 profile selects HTP
architecture V81, QNN SoC model ID 88, and 8 MB of VTCM. These values configure
Linux-side context generation for the Windows device; they are not a device
identifier or SDK version. Windows profiles are independent of Android/Linux
profiles (whose V81 SoC is `87`). Linux archives package Windows
target metadata under `custom_op/windows/targets/`
using `custom_op_windows_targets.json`. The Linux test runner generates and
validates contexts separately under `custom_op_windows_contexts/`. Windows
staging consumes those test outputs, retains their target metadata and hashes,
and shares only the architecture-matched
DSP package from the Linux producer. QA does not regenerate contexts or edit
manifests.

QNN may report Dynamic SDM (`2147483647`) on Windows. The runner records both
the reported target and the concrete context target. It requires exact HTP
architecture/VTCM and compares concrete reported SoC IDs exactly. Dynamic SDM
does not establish the physical SoC identity; successful HTP-only context
loading and numerical inference remain required. Unknown or different concrete
SoC IDs fail.

Use the same QAIRT SDK pin for the Linux and Windows builds. The Linux producer
builds both the x86_64 host package and the target DSP packages with Hexagon
tools. Archive the Linux tests, then run the packaged tests with Windows target
metadata to generate and validate the contexts. An Android build and Android
NDK are not required for this workflow:

```sh
export ORT_QNN_BUILD_UDO_OP_PACKAGES=ON
python qcom/build_and_test.py build_ort_linux_x86_64
python qcom/build_and_test.py archive_ort_linux_x86_64
ORT_QNN_UDO_TARGETS_DIR="$PWD/build/linux-x86_64/Release/custom_op/windows/targets" \
ORT_QNN_UDO_CONTEXT_DIR="$PWD/build/linux-x86_64/Release/custom_op_windows_contexts" \
sh build/linux-x86_64/Release/custom_op/run_custom_op_tests.sh
```

On a Windows build host, use
`python qcom/build_and_test.py build_ort_windows_arm64` with the same SDK pin.
Transfer the Linux build's `custom_op/`, `custom_op_windows_contexts/`, and SDK
identity stamp, plus the Windows build and SDK identity stamp, to the staging host.
Windows builds made before identity recording was added must be rebuilt.
Preserve the build-directory layout. The staging tool accepts either Ninja's `Release/` binary directory or
Visual Studio's `Release/Release/` directory. It verifies the context and package
and Windows build fingerprints against the QAIRT SDK. Matching directory names
are insufficient. Include required MSVC runtime DLLs from the normal Windows
test archive in the Windows binary directory before staging.

```sh
python qcom/scripts/all/custom_op/prepare_custom_op_windows.py \
  --linux-build build/linux-x86_64/Release \
  --windows-build build/windows-arm64/Release/Release \
  --contexts build/linux-x86_64/Release/custom_op_windows_contexts \
  --qairt-sdk /path/to/qairt/2.52.0.261104
```

The resulting Windows `custom_op/` directory includes DSP Custom Op packages,
contexts for V73/V81, same-SDK Windows runtime dependencies, a snapshot of the
Windows executables and DLLs, and an input hash manifest. The runner validates
and copies only manifest-listed binaries, selected runtime/DSP packages and context
files; additional files in the staged directories are ignored. The selected SDK
runtime takes precedence over matching Windows build DLLs. External signing
catalogs and descriptors are supplied separately. The runner does not read binaries
from the live build directory. Archive the staged Windows build with
`python qcom/build_and_test.py archive_ort_windows_arm64`, or transfer the binary
directory and its `custom_op/` together to the device. Include the MSVC runtime
DLLs required by the normal Windows test archive.

Windows hybrid AOT requires the Custom Op DSP package to be signed for the
Windows device. Arrange signing separately using an authorized signing process;
this repository does not provide or invoke a signing tool. Sign the staged
`libQnnMyAddOpPackage.so` and any runtime skel that requires signing. Keep the
staged libraries unchanged and place the resulting signing catalogs (`.cat`)
and any associated descriptors (`.inf`) in a separate directory on the device.
The SDK vendor catalog remains included with the runtime libraries.

Run the matching architecture with native ARM64 PowerShell 7:

```powershell
pwsh -NoProfile -File custom_op/run_custom_op_tests.ps1 `
  -HtpArch 73 -SigningArtifactsDirectory C:/custom-op-signing-artifacts
```

Repeat on a V81 device with `-HtpArch 81`. The runner copies the externally
prepared catalogs and descriptors into an isolated runtime directory,
queries the actual device target, and loads the Linux-generated pure EPContext
in a fresh process. Registration is exactly
`MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP`, with no Linux
host library and no `ORT_QNN_CUSTOM_OP_DOMAINS`. CPU fallback is disabled, and
MyAdd outputs are checked against the existing quantization tolerance. A second
fresh process must reject a missing DSP package without crashing.

Target/load/error XML reports and logs, the input hashes, and an
`aot-result.json` success record are retained in a new `aot-results-*`
directory beside `custom_op/`, outside the replaceable package. Existing result
directories cannot be reused. Move legacy results out of `custom_op/` before
restaging; staging rejects packages containing acceptance records. A failed command, skipped or missing test, modified input, or target
mismatch fails the run. Catalog presence alone does not establish that signing
succeeded; successful on-device inference is the required evidence. Preserve both
V73 and V81 results as manual QA acceptance evidence for Windows coverage.
Future Windows Custom Op CI integration requires a separate decision.
