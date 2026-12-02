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
Windows ARM64 AOT consumption and skel signing remain follow-up work.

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
fixture; such archives cannot run the Custom Op QA lane.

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
