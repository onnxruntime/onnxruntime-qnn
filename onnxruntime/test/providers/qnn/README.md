# ONNX Runtime QNN Execution Provider Tests
## Overview
The `onnxruntime/test/providers/qnn` directory contains tests for the Qualcomm
Neural Network (QNN) execution provider. They check component behavior, QNN graph
structure, numerical results, and interactions between EP components.

## Directory structure

Tests are organized **tier-based**: each testing tier is a top-level sibling
directory, with shared infrastructure factored out alongside them.

```
test/providers/qnn/
├── *.cc                # Existing op-level and legacy tests (QnnHTPBackendTests, QnnCPUBackendTests, …)
│                       #   — existing legacy tests; being migrated into the tiers below
├── legacy/             # Existing legacy cases moved out of the root during migration;
│                       #   still compiled and run until separately retired or replaced
├── infra/              # Cross-tier mocks, stub backends and golden utilities;
│                       #   independent of any tier directory
├── test_support/       # Shared test data/helpers and builder-grouped operator specs/assertions;
│                       #   reused by the applicable tiers
├── component/          # Function/component-level white-box tests — require a QNN EP
│                       #   internal-symbol test build; some use libQnnHtp.so for op validation (no session)
├── snapshot/           # Op-builder snapshot tests — diff the QNN JSON graph produced by
│                       #   the op builder against a stored golden (real backend, no finalize)
├── session_snapshot/   # Session-level snapshot tests — diff the QNN JSON graph after the
│                       #   initialization, optimization and partitioning steps against a golden
├── accuracy/           # Per-op accuracy tests — route a model through a real session and
│                       #   check numerical results and expected EP node assignment
└── integration/        # EP component interactions and flows through a real backend
                        #   and an ORT session (initialization, compilation or execution)
```

Choose the tier by **what the test verifies**. Creating an ORT session alone does
not make a test an Integration test: Accuracy and Session Snapshot also use sessions.
A platform requirement such as Windows ARM64 or the number of production files
the test exercises does not determine its tier.

| Validation purpose | Where to add |
|---|---|
| Function/component behavior, error handling, or op-builder validation without an ORT session | `component/` |
| QNN graph produced directly by an op builder (JSON golden) | `snapshot/` |
| QNN graph after ORT session initialization, optimization, and partitioning (JSON golden) | `session_snapshot/` |
| Numerical results and expected EP node assignment | `accuracy/` |
| Interactions or flows between EP components through a real ORT session | `integration/` |

### Test-tier examples

The migrated Tile tests split rejection, graph structure, and numerical checks
across three tiers. Clip and Transpose show two other validation purposes.

| Tier | What this example checks | Existing test |
|---|---|---|
| Component | Tile rejects dynamic repeats without an ORT session; checks the failure status and the `dynamic repeats` error message. | [Tile Component](component/builder/opbuilder/tile_test.cc): `QnnUnit_Tile_ComponentTest.Tile_DynamicRepeats_Unsupported` |
| Snapshot | Tile's op builder composes a QNN graph and compares it with a golden for U8/U16 cases. | [Tile Snapshot](snapshot/builder/opbuilder/tile_test.cc): `QnnSnapshot_Tile_OpBuilder_QDQTest.Case/Tile_U8_Rank4` and `Case/Tile_U16_Rank4` |
| Accuracy | Tile runs U8/U16 QDQ models, checks numerical results against CPU references, and requires all nodes to be assigned to QNN EP. | [Tile Accuracy](accuracy/builder/opbuilder/tile_test.cc): `QnnAcc_Tile_Accuracy_QDQTest.Case/Tile_U8_Rank4` and `Case/Tile_U16_Rank4` |
| Session Snapshot | Clip compares the QNN graph dumped during ORT session initialization, after pre-partition optimization and partition transforms, with a golden. | [Clip Session Snapshot](session_snapshot/builder/opbuilder/clip_test.cc): `QnnSnapshot_Clip_Session_QDQFloatTest.Case/Clip_U8_DefaultMinMax_Rank4` |
| Integration | A Transpose model passes through the model editor, real session creation, execution, and output metadata APIs; checks one output with shape `[1,4,3]`. | [Transpose session flow](integration/ort_api_test.cc): `QnnInteg_OrtApiTest.TransposeAttr_CoversOrtNodeAttrHelperFoundInt64s` |

Not every operator needs tests in all five tiers. One scenario can span several
tiers, but each tier should check a different responsibility. Using an ORT session
alone does not make a test an Integration test.

Reuse maintained shared specs, such as the [Tile specs](test_support/builder/opbuilder/tile/tile_specs.h),
to keep shapes, attributes, and backend settings aligned. Check existing tests and
coverage before adding cases, and avoid repeating the same check in several tiers.

### Legacy test files

`legacy/` holds existing tests retained during migration. Moving a file here does
not disable its tests: CMake includes this directory, and the original suite names
and Google Test filters remain unchanged. Remaining CPU/GPU tests keep their
existing backend setup, platform guards, and enabled/disabled states.

Current migration work prioritizes HTP tests. GPU migration is planned for a later
phase, with no fixed schedule. Tests that have not migrated can remain in the root
or `legacy/` with their existing execution conditions. Maintain those cases and
their fixes until a separate change migrates or retires them.

If a legacy file's comment says its HTP tests have migrated, **new HTP scenarios
must go into the corresponding focused tiers**, following the maintained test and
spec paths listed in that file. Do not add those scenarios back to the root or
`legacy/`. Any transition guidance allowing Accuracy tests in the root applies
only to scenarios that have not migrated.

For other new coverage, prefer the focused tiers and maintained shared specs.
If a new case cannot yet run in the focused infrastructure, a temporary addition
to a legacy file is allowed when its limitation and migration follow-up are
documented. This exception does not apply to HTP scenarios already marked as
migrated. Migrate or retire existing CPU and GPU cases in separate changes when
their replacement coverage or retirement is established.

For example, `legacy/tile_test.cc` retains two enabled CPU cases; its HTP cases
have migrated to the focused Tile Component, Snapshot, and Accuracy tests.

Prefer `accuracy/builder/opbuilder/tile_test.cc` for new Tile GPU accuracy cases.
Extend that file with a separate GPU suite, GPU-specific specs, and GPU backend
options. Keep the GPU testcase identities distinct from the HTP cases so routing
preserves the backend being tested. The current Tile QDQ suite/specs and Snapshot
helpers support HTP only; GPU Snapshot support is a separate follow-up. Accuracy
cases can run independently until matching GPU Snapshot coverage is available.

## Source alignment and file naming

After choosing a tier, add the case to an existing suite if it covers the same
behavior and its fixture fits. If a file mixes independent checks that belong to
different tiers, place each check in the tier for the behavior it verifies.

For a distinct flow across components, name the Integration test file after the
flow it verifies. The test file does not need a matching production `.cc` file.
For example, EPContext tests can be split by what they verify:

- Checks of which EPContext `source` values are accepted belong in the existing
  [ONNX context model helper tests](component/onnx_ctx_model_helper_test.cc),
  which exercise `GraphHasEpContextNode` with recognized and unknown sources.
- Exporting an EPContext on a virtual NPU, then loading it on a physical NPU
  with compilation disabled and checking inference results, belongs in
  `integration/`, for example `integration/qnn_ep_context_roundtrip_test.cc`.
  The existing `CrossDevicePrepare` test checks export only.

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

For goldens published by nightly CI, the last directory component must match the
paired Accuracy group after lowercasing both names and removing underscores. If
the directory derived from the test filename does not match, pass `golden_subdir`
explicitly to `AssertSnapshotJson` or `AssertSessionSnapshotJson`. Use a path
relative to the golden root, including the tier, such as
`snapshot/builder/opbuilder/inverse` for the `Inverse` Accuracy group.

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
