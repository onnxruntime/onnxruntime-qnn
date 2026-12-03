# HTP Custom Op tests

Run `sh custom_op/run_custom_op_tests.sh` from an unpacked Linux x86_64 or
Android aarch64 test archive, or from the final consolidated QA test package. No Python, LLVM, Hexagon SDK, or op-package
generator is needed on the test host. The archive contains the matching ORT/QNN
libraries and provider test executable alongside this directory.

The script tests JIT inference and domain registration, loads the packaged
Linux-generated EPContext in a separate process without
`ORT_QNN_CUSTOM_OP_DOMAINS`, and generates and reloads a fresh native context.
Any failed or skipped test fails the script. XML reports are written beside
the provider test executable.

`contexts/73` targets `htp_arch=73`, `soc_model=60`, `vtcm_mb=8`.
`contexts/81` targets `htp_arch=81`, `soc_model=87`, `vtcm_mb=8`.
Each contains the source QDQ model, an EPContext model, its external binary,
and target metadata. Linux x86_64 archives test all targets on the HTP simulator.
Linux producers and Android archives include v75 (`soc_model=57`) and v79 (`soc_model=69`),
with `vtcm_mb=8`, for the device CI matrix. The script queries the device
architecture and selects its matching context and DSP library. JIT and generation use both host and DSP package halves;
pure EPContext consumption registers only the DSP half.

Contexts are produced with the archive build's native Linux provider tests and
QNN SDK. Packages and context binaries must stay together across SDK upgrades.
Successful builds record a SHA-256 fingerprint of the QAIRT `sdk.yaml` build
manifest. Context generation and Linux ARM64 staging compare that identity,
not the SDK's absolute path or directory name. This supports Docker-to-host
archive preparation. Rebuild older outputs that lack the identity stamp.

Native Linux ARM64 is an AOT-only consumer. Its archive contains the Linux
producer's contexts and DSP custom packages, plus SDK-matched ARM64 QNN runtime
and DSP backend libraries in `custom_op/runtime`. Run the same shell command;
it queries the device and loads only the matching architecture/SoC/VTCM context,
without JIT, context generation, or a host custom package. Unsupported or
mismatched targets and skipped tests fail. The device must provide its platform
RPC driver libraries. Linux x86_64 requires the system C++ runtime libraries
used by the host custom package, but no compiler installation.

On an x86_64 Linux builder, the Linux ARM64 archive tasks prepare their native
producer dependency automatically. On a native ARM64 builder, set
`ORT_QNN_UDO_HOST_BUILD` to an unpacked SDK-matched Linux x86_64 producer directory
containing `custom_op/`. `ORT_QNN_BUILD_UDO_OP_PACKAGES=OFF` explicitly omits the
fixture from the archive, including fixtures left by an earlier enabled build;
such archives cannot run the Custom Op QA lane.

QA repacking preserves the complete `custom_op/` tree beside the provider test
executable and copies its matching sibling loader libraries. Keep the tree and
libraries together when relocating or deploying the final package.

The default Linux QDC cohort runs ordinary tests without requiring CustomOp
execution. Select an available native Linux ARM64 device with HTP V73, V75,
V79 or V81 to enable the required AOT lane:

```sh
QDC_QLI_CUSTOM_OP_DEVICE_ID="supported-device-id" \
QDC_QLI_CUSTOM_OP_HTP_ARCH=73 \
python qcom/build_and_test.py test_ort_qdc_linux_aarch64_oe_gcc11_2
```

The wrapper forwards both selections to QDC. The device's queried architecture
must match the selected cohort, and all required fixtures/tests must pass;
missing artifacts or skipped tests remain failures. For a local Appium run,
set `custom_op_htp_arch` in the test configuration together with the matching
device connection. Availability of a supported Linux device and its actual
AOT results remain separate from host staging and command-planning checks.

Windows ARM64 packages require `msvcp140.dll`, `msvcp140_1.dll` and
`vcruntime140.dll`. Windows x64 additionally requires `vcruntime140_1.dll`;
repacking preserves that DLL on ARM64 when the target redist supplies it.

## Opt-in Windows ARM64 spike

Windows HTP Custom Op support remains conditional. This spike tests only AOT
consumption on native Windows ARM64 with HTP V73 or V81. Windows JIT, graph
preparation, x64, ARM64EC, and ARM64X are outside its scope. Both V73 and V81
device runs must pass before the spike establishes the planned Windows coverage.

Windows Custom Op validation is a manual QA acceptance test. Its artifact
preparation and device runs are independent of required per-PR CI: the build
owner obtains matching Linux and Windows outputs, stages the complete Windows
package, and delivers it to QA. The standalone runner executes when a device
is available. Linux host generation and packaging regression checks can run
without a Windows device. Windows Custom Op CI handoff and QDC integration
are deferred.

Windows producer profiles use `73:60:8` and `81:88:8`, independently of
Android/Linux profiles (whose V81 SoC is `87`). Native Linux archive creation
generates and validates the Windows contexts under `custom_op/windows/contexts/`
using `custom_op_windows_targets.json`. Windows staging selects that profile,
retains its target metadata and hashes, and shares only the architecture-matched
DSP package from the Linux producer. QA does not regenerate contexts or edit
manifests.

QNN may report Dynamic SDM (`2147483647`) on Windows. The runner records both
the reported target and the concrete context target. It requires exact HTP
architecture/VTCM and compares concrete reported SoC IDs exactly. Dynamic SDM
does not establish the physical SoC identity; successful HTP-only context
loading and numerical inference remain required. Unknown or different concrete
SoC IDs fail. Previous Dynamic SDM context runs do not validate these new
concrete Windows producer profiles; rerun both Windows devices.

Use the same QAIRT SDK pin for the Linux and Windows builds. The Linux producer
builds both the x86_64 host package and the target DSP packages with Hexagon
tools. Archive the Linux tests to generate and validate the contexts. An Android
build and Android NDK are not required for this spike:

```sh
export ORT_QNN_BUILD_UDO_OP_PACKAGES=ON
python qcom/build_and_test.py build_ort_linux_x86_64
python qcom/build_and_test.py archive_ort_linux_x86_64
```

On a Windows build host, use
`python qcom/build_and_test.py build_ort_windows_arm64` with the same SDK pin.
Transfer the Linux build's `custom_op/`, its SDK path stamp, and the Windows
build and SDK path stamp to the staging host. Preserve the build-directory
layout. The staging tool accepts either Ninja's `Release/` binary directory or
Visual Studio's `Release/Release/` directory. It needs the same-version QAIRT SDK,
including the Windows DLLs and Hexagon runtime skels and catalogs.

```sh
python qcom/scripts/all/prepare_custom_op_windows.py \
  --linux-build build/linux-x86_64/Release \
  --windows-build build/windows-arm64/Release/Release \
  --qairt-sdk /path/to/qairt/2.52.0.261104
```

The resulting Windows `custom_op/` directory includes only DSP Custom Op
packages, contexts for V73/V81, same-SDK Windows runtime dependencies, and an
input hash manifest. Archive the staged Windows build with
`python qcom/build_and_test.py archive_ort_windows_arm64`, or transfer the binary
directory and its `custom_op/` together to the device. Include the MSVC runtime
DLLs required by the normal Windows test archive.

Install the team's QAIRT signing tool on the Windows device first. Run the
matching architecture with native ARM64 PowerShell 7:

```powershell
pwsh -NoProfile -File custom_op/run_custom_op_tests.ps1 `
  -HtpArch 73 -SignTool C:/tools/QAIRT-signing-tool/sign_script.ps1
```

Repeat on a V81 device with `-HtpArch 81`. The runner signs an isolated copy of
the user package and runtime skel, requires the signing catalog and descriptor,
queries the actual device target, and loads the Linux-generated pure EPContext
in a fresh process. Registration is exactly
`MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP`, with no Linux
host library and no `ORT_QNN_CUSTOM_OP_DOMAINS`. CPU fallback is disabled, and
MyAdd outputs are checked against the existing quantization tolerance. A second
fresh process must reject a missing DSP package without crashing.

Signing logs, target/load/error XML reports and logs, the input hashes, and a
`spike-result.json` success record are retained in a new `spike-results-*`
directory. A failed command, skipped or missing test, modified input, or target
mismatch fails the run. Catalog presence alone does not establish that signing
works; successful on-device inference is the required evidence. Preserve both
V73 and V81 results as manual QA acceptance evidence for Windows coverage.
Future Windows Custom Op CI integration requires a separate decision.
