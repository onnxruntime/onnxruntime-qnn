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
Windows hybrid AOT and signing are outside this milestone.
