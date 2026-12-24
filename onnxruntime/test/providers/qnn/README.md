# ONNX Runtime QNN Execution Provider Tests
## Overview
1. The `onnxruntime/test/providers/qnn` directory contains integration tests for the Qualcomm Neural Network (QNN) execution provider.
2. Most testcases run an ONNX model through the QNN-EP, then verifies the inference result against the one on CPU-EP

## Directory structure

Tests are organized **tier-based**: each testing tier is a top-level sibling
directory, with shared infrastructure factored out alongside them.

```
test/providers/qnn/
├── *.cc                # Op-level accuracy tests (QnnHTPBackendTests, QnnCPUBackendTests, …)
│                       #   — legacy integration tier; being migrated into the tiers below
├── infra/              # Cross-tier mocks, stub backends and golden utilities;
│                       #   independent of any tier directory
├── test_support/       # Shared test data/helpers and builder-grouped operator specs/assertions;
│                       #   reused by the applicable tiers
├── component/          # Function/component-level white-box tests — require a QNN EP
│                       #   internal-symbol test build; some use libQnnHtp.so for op validation (no session)
├── snapshot/           # Op-builder snapshot tests — diff the QNN JSON graph produced by
│                       #   the op builder against a stored golden (real backend, no finalize)
├── session_snapshot/   # Session-level snapshot tests — diff the QNN JSON graph after the
│                       #   full ORT session (optimizer + partition transforms) against a golden
├── accuracy/           # Per-op accuracy tests — route a model through a real session and
│                       #   compare inference results; share op specs with the snapshot tier
└── integration/        # Targeted pipeline integration tests — require a real backend and
                        #   a full session (GetCapability + Compile + Execute); exercise
                        #   specific EP internal code paths rather than op accuracy
```

**During the transition period**, new tests should follow this rule:

| Test type | Where to add |
|---|---|
| Pure function / op-builder logic, no session (white-box) | `component/` |
| Op-builder → QNN graph structure (JSON golden) | `snapshot/` |
| Post-session QNN graph structure (JSON golden) | `session_snapshot/` |
| Op-level correctness / inference accuracy vs CPU EP | `accuracy/` for a spec-shared per-op case, or the `qnn/` root |
| Targets a specific EP internal code path with a minimal inline model | `integration/` |

The long-term plan is to migrate op-level tests from the `qnn/` root into the
tiers above. (Aspirational; no fixed timeline.) Until then, both coexist.

## Source alignment and file naming

Within each tier, follow the corresponding production directory structure where
practical. Op-builder tests mirror `core/providers/qnn/builder/opbuilder/` under
`test/providers/qnn/<tier>/builder/opbuilder/`.

- **Test files follow the owning builder:** `<builder>_op_builder.cc` maps to
  `<builder>_op_test.cc`, retaining `_op`. Trace factory registration and the actual
  implementation; the ONNX op name or legacy test filename alone does not identify
  the builder.
- **Operator-specific assertions follow the ONNX op:** group them under
  `test_support/builder/opbuilder/<builder>/`, with filenames such as
  `<onnx-op>_graph_assertions.h`. A shared builder can have
  separate support files for each of its ONNX ops. Mirror nested source directories
  in the test and support paths when applicable.
- **Operator specs follow the ONNX op:** shared specs use
  `test_support/builder/opbuilder/<builder>/<onnx-op>_specs.h`, alongside the
  operator assertions. Preserve maintained spec locations during migrations;
  reorganizing them requires an explicitly scoped layout change.
- **Shared infrastructure follows its responsibility:** keep framework owners and
  reusable data, quantization and graph helpers shared rather than duplicating them
  in every operator directory.

Examples of builder-based test filenames:

| Production source | Focused test filename |
|---|---|
| `mean_op_builder.cc` | `mean_op_test.cc` |
| `simple_op_builder.cc` | `simple_op_test.cc` |
| `reshape_op_builder.cc` | `reshape_op_test.cc` |

Flatten uses the Reshape builder, so its focused layout is:

```text
onnxruntime/core/providers/qnn/builder/opbuilder/reshape_op_builder.cc

onnxruntime/test/providers/qnn/
├── component/builder/opbuilder/reshape_op_test.cc
├── snapshot/builder/opbuilder/reshape_op_test.cc
├── accuracy/builder/opbuilder/reshape_op_test.cc
└── test_support/builder/opbuilder/reshape/
    ├── flatten_specs.h
    └── flatten_graph_assertions.h
```

Create only the tiers needed by the tested contracts. Suite and scenario names
retain their operator/contract identities independently of the file grouping.
Use Component for isolated translation contracts when it provides sufficient
assertions. Every Snapshot or Session Snapshot scenario requires a corresponding
Accuracy scenario for safe fallback; Accuracy can also exist independently.
Preserve existing golden identities when moving test files; use an explicit golden
directory where the default depends on the caller filename.

The legacy file remains the migration audit/PR unit. Cases from one legacy file
can be split across multiple builder-based focused files in the same PR. New files
follow this convention; existing names and layouts may be retained with a separate
cleanup follow-up, without treating naming-only differences as parity gaps.

## Building the Tests
The tests are built as part of the regular ONNX Runtime build. After a successful build you will have an executable named
- onnxruntime_provider_test.exe   (Windows)
- onnxruntime_provider_test      (Linux/macOS)

When building tests with `--ort-prebuilt`, also pass `--ort-test-assets <PATH>` or set
`ORT_TEST_ASSETS_ROOT`. The path must be an extracted ORT tree with a `VERSION_NUMBER` matching the
pre-built SDK and an `onnxruntime/test/testdata` directory. Android test APK builds additionally require
`java/src/test/android/app/src/androidTest/assets/sigmoid.ort` under the same root. Build-only tasks do not
require these assets.

## Running the Tests
The Linux x86_64 and Windows test runners accept `QNN_UT_RUN_ACCURACY=1` to include
all registered `QnnAcc_*` cases in the provider-test run. Linux x86_64 and Windows
ARM64 nightly production tests enable this through the reusable workflow's
`run_qnn_accuracy` input. The default remains off for other production callers.
Linux internal-symbol two-pass routing and explicit Snapshot exclusions still
apply, and individual tests keep their existing runtime skip conditions.

To rerun the Linux x86_64 nightly production tests with Accuracy enabled, use
the commit and QAIRT SDK from the failing run. With the matching build and test
data already available, run:

```bash
QNN_UT_RUN_ACCURACY=1 python3 qcom/build_and_test.py \
  --config Release --target-py-version 3.12 \
  test_ort_linux_x86_64_ubuntu_22_04 --only
```

Use the configuration and Python version from the failing run. The `--only`
flag runs the listed test task without rebuilding.

To return to the default filter that excludes Accuracy, unset
`QNN_UT_RUN_ACCURACY` or set it to `0` before rerunning the test task.

Nightly production callers also enable `publish_test_results`. After a test step
succeeds or fails, its JUnit XML files, available CTest logs, and `metadata.json`
are bundled in a ZIP. The workflow attempts to upload the ZIP to Artifactory
after required build artifact uploads, and keeps a copy in GitHub Actions for
seven days. An Artifactory upload failure generates a warning and does not
change the test result or block nightly publication. Metadata records the
commit, run URL, platform, build configuration, Accuracy setting, and test-step
outcome. It also records the QAIRT SDK version and manifest SHA-256 from the
configured build.
Test archives carry that manifest to runners on other machines. If the manifest
is missing, empty, or cannot be read, both SDK fields are null. If the file can
be read but its version cannot be parsed, only the version is null; the manifest
SHA-256 is still recorded. Available results are published either way. Missing
JUnit reports are recorded as an empty list, including when tests fail before
writing a report. The artifact name includes the platform,
configuration, Python version, run ID, and attempt. Existing GitHub test-result
artifacts remain available.
Results are stored under `qa/<qa_tag>/test-results/`, alongside the nightly build
artifacts, using the existing 60-day retention policy for `qa/nightly-*` folders.
The release workflow resolves the QA tag once and shares it with both build/test
jobs and QA artifact publication. An invalid custom tag stops the release
before any builds or tests start. Nightly test reports are published by default
in the release workflow, even if `skip_publish_qa: true` skips the QA build
artifacts. Set `publish_test_results: false` to turn off report publication.
If you run the build-artifacts workflow directly, set `publish_test_results: true`
and provide a destination `qa_tag`.

Linux x86_64 and manylinux ARM64 nightly jobs clean their local build or extracted
test outputs after the upload steps, including when tests fail. Uploaded test
archives and reports remain available.

1. QNN supports several backends. You can use the standard Google‑Test syntax for filtering:
    - `onnxruntime_provider_test.exe --gtest_filter=QnnCPUBackendTests.*`
    - `onnxruntime_provider_test.exe --gtest_filter=QnnHTPBackendTests.*`
    - `onnxruntime_provider_test.exe --gtest_filter=QnnGPUBackendTests.*`
    - `onnxruntime_provider_test.exe --gtest_filter=QnnIRBackendTests.*`
2. Saving Test Artifacts
    - For debugging it is often helpful to keep the intermediate files that the tests generate. The following environment
    variables are recognized by the test binary:
        - `QNN_DUMP_ONNX`: Saves the input ONNX model used for the test
        - `QNN_DUMP_JSON`: Save json qnn graph with provider_option `dump_json_qnn_graph`
        - `QNN_DUMP_DLC`: Saves the compiled QNN DLC file by specifying the provider_option `backend_path` to `QnnIr.dll`
    - The artifacts will be saved to a directory named with `<TestSuite>_<TestName>`
        ```
        .
        ├── QnnCPUBackendTests_BatchNorm2D_fp32         # RunQnnModelTest
        │   ├── dumped_f32_model.onnx                   # float32 ONNX model
        │   ├── QNNExecutionProvider_QNN_XXXX_X_X.dlc
        │   └── QNNExecutionProvider_QNN_XXXX_X_X.json
        ├── QnnHTPBackendTests_BatchNorm_FP16           # TestFp16ModelAccuracy
        │   ├── dumped_f16_model.onnx                   # float16 ONNX model
        │   ├── dumped_f32_model.onnx                   # float32 ONNX model
        │   ├── QNNExecutionProvider_QNN_XXXX_X_X.dlc
        │   └── QNNExecutionProvider_QNN_XXXX_X_X.json
        └── QnnHTPBackendTests_BatchNorm2D_U8U8S32      # TestQDQModelAccuracy
            ├── dumped_f32_model.onnx                   # float32 ONNX model
            ├── dumped_qdq_model.onnx                   # QDQ ONNX model
            ├── QNNExecutionProvider_QNN_XXXX_X_X.dlc
            └── QNNExecutionProvider_QNN_XXXX_X_X.json

        # All artifact files are placed under the current working directory from which the test binary is invoked.
        ```
3. Verbose
    - `QNN_VERBOSE`: Sets the ONNX Runtime log level to `ORT_LOGGING_LEVEL_VERBOSE`

4. You can enable any combination of these environment variables, for example:
    - On Linux/macOS
        ```bash
        export QNN_DUMP_ONNX=1
        export QNN_DUMP_JSON=1
        export QNN_DUMP_DLC=1
        export QNN_VERBOSE=1
        ```
    - On Windows
        ```cmd
        set QNN_DUMP_ONNX=1
        set QNN_DUMP_JSON=1
        set QNN_DUMP_DLC=1
        set QNN_VERBOSE=1
        ```
        ```ps1
        $Env:QNN_DUMP_ONNX = "1"
        $Env:QNN_DUMP_JSON = "1"
        $Env:QNN_DUMP_DLC = "1"
        $Env:QNN_VERBOSE = "1"
        ```

# Note
- An issue on QNN backends can prevent the test artifacts from being successfully saved.
- The `onnxruntime_provider_test.exe` does not automatically delete the artifact directories, so you may want to prune them after a debugging session.
