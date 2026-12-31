# QNN EP Component-Tier Unit Tests

## Why this directory exists

Many older tests in `onnxruntime/test/providers/qnn/` use a full ORT session to
check operator accuracy. Their runtime and hardware requirements depend on the
backend and platform. Component tests isolate behavior that can be checked without
an ORT session, such as function logic, error handling, and op-builder validation.

The `component/` subdirectory is the **component tier** in the tier-based test layout:
function-level and component-level white-box tests that target the internal logic of the
QNN EP. No on-device hardware is required. The tier is enabled on internal-symbol test
builds that link the test binary directly against the shared QNN EP and export EP-internal
symbols. Coverage instrumentation is optional and is only needed for coverage reports.
Until a build opts into internal-symbol access, these test bodies compile out through the
`QNN_EP_INTERNAL_SYMBOL_ACCESS` guard. Tests that exercise op validation load the
platform QNN HTP backend locally on the host (`libQnnHtp.so` on Linux, `QnnHtp.dll` on
Windows; validation only, not graph execution); those tests are automatically skipped if
the SDK is unavailable.

Shared test infrastructure (mocks, stub backends, the `OpBuilderTestContext` wrapper factory, and golden helpers) lives one level up in `infra/` and is reused by sibling tiers as they are enabled. Include it via `test/providers/qnn/infra/qnn_unit_test_utils.h`.

## What problem this solves

Because the QNN EP ships as a dynamically loaded plugin (`MODULE` library), its internal symbols are not normally accessible to external test binaries. The existing integration tests work around this by testing only through the public EP interface.

This unit test infrastructure solves the problem through an **internal-symbol test build mode**
enabled by the explicit `onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS` CMake option. Coverage
builds also enable this mode:

1. Rebuilds the EP as a `SHARED` library so the test binary can link against it directly.
2. Exports internal symbols through the platform-specific test-build linker configuration.
3. Defines `QNN_EP_INTERNAL_SYMBOL_ACCESS=1`, which activates the test code in this directory.

All test code in this directory is guarded by `#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS`, so it compiles to empty translation units unless this mode is enabled and has no impact on production binaries.

## Current test suites

| File | Test suite | Source file covered |
|---|---|---|
| `qnn_def_test.cc` | `QnnUnit_DefTest` | `builder/qnn_def.cc` |
| `qnn_model_wrapper_test.cc` | `QnnUnit_ModelWrapperTest` | `builder/qnn_model_wrapper.cc` |
| `qnn_node_group_test.cc` | `QnnUnit_FusionValidation/QnnUnit_NodeGroupFusionValidationTest` (parameterized) | `builder/qnn_node_group/qnn_node_group.cc` |
| `qnn_quant_params_wrapper_test.cc` | `QnnUnit_QuantParamsWrapperTest` | `builder/qnn_quant_params_wrapper.cc` |
| `qnn_model_test.cc` | `QnnUnit_ModelTest` / `QnnUnitModelExecutionTest` | `builder/qnn_model.cc` (including partition-contract validation before binding/execution) |
| `qnn_utils_test.cc` | `QnnUnit_UtilsTest` | `builder/qnn_utils.cc` |
| `qdq_node_group_selector_test.cc` | `QnnUnit_QdqNodeGroupSelectorTest` | `qdq_node_group_selector.cc` |
| `qnn_ep_profiler_test.cc` | `QnnUnit_EpProfilerTest` | `qnn_ep_profiler.cc` (ORT API v25+) |
| `ep_context_io_dispatch_test.cc` | `QnnUnit_EpContextIoDispatchTest` / `QnnUnit_CallbackBufferTest` | `builder/ep_context_io_dispatch.cc` / `builder/qnn_backend_manager.cc` / `builder/onnx_ctx_model_helper.cc` (callback buffer ownership) |
| `ort_api_test.cc` | `QnnUnit_OrtApiTest` | `ort_api.cc` |
| `qnn_backend_manager_test.cc` | `QnnUnit_BackendManagerTest` (stub, no real lib) / `QnnUnit_BackendManagerHtpTest` (loads a real backend, skips when unavailable) | `builder/qnn_backend_manager.cc` |
| `qnn_backend_system_dlc_plugin_test.cc` | `QnnUnit_BackendSystemDlcPluginTest` (stubbed QNN System API) / `QnnUnit_BackendSystemDlcPluginHtpTest` (loads a real backend + `libQnnSystem.so`, skips when unavailable) | `builder/qnn_backend_system_dlc_plugin.cc` |
| `qnn_backend_profiling_manager_test.cc` | `QnnUnit_BackendProfilingManagerTest` | `builder/qnn_backend_profiling_manager.cc` |
| `onnx_ctx_model_helper_test.cc` | `QnnUnit_OnnxCtxModelHelperTest` | `builder/onnx_ctx_model_helper.cc` |
| `qnn_execution_provider_test.cc` | `QnnUnit_ExecutionProviderTest` | `qnn_execution_provider.cc` |
| `qnn_execution_provider_test.cc` | `QnnUnit_ExecutionProviderHtpTest` | `qnn_execution_provider.cc` (real HTP backend paths) |
| `qnn_shape_inference_test.cc` | `QnnUnit_ShapeInferenceTest` / `QnnUnit_ShapeContractTest` | `builder/shape_inference/qnn_shape_inference.cc`, `qnn_shape_contract.cc`, `qnn_shape_ort_adapter.cc` (real, load-only ORT standard inference; no QNN execution) |

The standard adapter reuses Core-inferred output element types because the public Model Editor
requires typed outputs. Missing shapes are inferred in the disposable view; missing types,
unsupported attributes/subgraphs or lost symbolic identities remain unresolved. Numeric capacity
inference does not qualify execution. The persisted contract carries fixed I/O, capacity
qualification and physical bindings, not padding tail values or runtime counts.

Op-builder tests use `component/builder/opbuilder/<builder>_op_test.cc`, following
the actual implementation owner and the shared
[source-alignment and naming rules](../README.md#source-alignment-and-file-naming).
Suite names identify the tested operator or contract. Keep function/component
behavior, error handling, and op-builder validation without an ORT session here.
Use Snapshot for the op-builder QNN graph, Session Snapshot for the graph after
ORT session initialization and transforms, Accuracy for numerical results and
expected EP node assignment, and Integration for interactions between EP
components through a real session. Creating a session alone does not determine
the tier. Follow the [shared placement and migration rules](../README.md#directory-structure),
including the maintained paths in legacy files whose HTP tests have migrated.

The same scenario can need checks in several tiers. Reuse maintained specs from
`test_support/` and use each tier to check a different part of the scenario.
See the [test-tier examples](../README.md#test-tier-examples) for concrete test references.

## Benefits

- **No on-device hardware required** — tests run on host builds. The QNN HTP SDK library (`libQnnHtp.so` on Linux, `QnnHtp.dll` on Windows) executes locally for op validation; no Qualcomm device is needed.
- **Fast feedback loop** — tests compile and run in seconds on supported host builds.
- **Regression protection** — uncovered paths that later break are caught before integration.
- **Coverage-driven quality** — the infrastructure enables systematic identification and elimination of untested branches in core EP logic.

## Running the tests

```bash
# Full coverage build, test, and HTML report
python qcom/build_and_test.py coverage_linux_x86_64

# Run only the component-level tests after the coverage build.
cd build/linux-x86_64/RelWithDebInfo
./onnxruntime_provider_test --gtest_filter="QnnUnit_*"
```

```bash
# Internal-symbol build without coverage instrumentation, for component,
# snapshot, and accuracy tier validation.
python qcom/build_and_test.py build_ort_linux_x86_64_internal_symbols

# Run only the component-level tests after the internal-symbol build.
cd build/linux-x86_64-internal-symbols/Release
./onnxruntime_provider_test --gtest_filter="QnnUnit_*"
```

```powershell
# Windows x86-64 internal-symbol test build. The result is test-only and must
# not be used as a production QNN EP artifact.
python qcom/build_and_test.py build_ort_windows_x86_64_internal_symbols --config Release

# Run only the unit tests after the Windows internal-symbol build.
build\windows-x86_64-internal-symbols\Release\onnxruntime_provider_test.exe --gtest_filter="QnnUnit_*"
```

## Adding new unit tests

### Policy

Review standards for new tests in this directory.

**File structure**
- Add to the existing owning test file where appropriate. New op-builder files use `<builder>_op_test.cc` and source-aligned directories per the [shared naming rules](../README.md#source-alignment-and-file-naming); existing layouts may be handled by a separate cleanup.
- Wrap everything except `#include "gtest/gtest.h"` in `#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS` ... `#endif`. (Keep the gtest include outside the guard so the file always parses; the body becomes an empty TU when internal-symbol access is disabled.) Files without this guard will fail to link against EP-internal symbols in normal builds.
- Test suite name: `QnnUnit_<Component>Test`. Test name: `<Function>_<Scenario>_<ExpectedResult>` (e.g., `ValidateQnnNode_HtpBackend_Relu_Succeeds`).

**Minimal example**

A complete file showing the required layout. Use this as a starting template:

```cpp
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

TEST(QnnUnit_ModelWrapperTest, GetQnnBackendType_ReturnsHTP) {
  OpBuilderTestContext ctx;
  qnn::ModelSettings settings{};
  auto wrapper = ctx.CreateWrapper(settings, qnn::QnnBackendType::HTP);
  EXPECT_EQ(wrapper->GetQnnBackendType(), qnn::QnnBackendType::HTP);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
```

For richer patterns (real backend handle, OrtApi stubs, error paths, override maps), read the existing `qnn_def_test.cc` and `qnn_model_wrapper_test.cc` in this directory.

**Mock strategy**

Pick the lowest-cost layer that lets you write the test. Cost increases top to bottom.

| Dependency under test | Approach |
|---|---|
| Pure logic / utility — touches neither QNN nor ORT | Direct call, no fixture |
| Needs `OrtApi` but no real graph/logger object | Declare an `OrtApi stub{}` locally and stub only the function pointers your test path exercises |
| Needs `QnnModelWrapper`, no real graph/logger | Use `OpBuilderTestContext` from `qnn_unit_test_utils.h` (bundles `OrtApi` stub + a `StubBackendManager` + passes `nullptr` graph/logger). Relies on the wrapper's test-only ctor overload |
| Needs the QNN backend interface but no real SDK | Use `StubBackendManager` from `qnn_unit_test_utils.h` and override the function pointers your test path exercises (e.g. `ctx.qnn_interface.graphAddNode = ...`). `QnnModelWrapper` reads the interface, backend handles, backend type, and HTP arch through `QnnBackendManager`, so they must be stubbed on the manager rather than passed in |
| Needs a real `Qnn_BackendHandle_t` (e.g., `backendValidateOpConfig`) | Use `QnnRealHtpBackendContext`: load the platform HTP backend (`libQnnHtp.so` on Linux, `QnnHtp.dll` on Windows) + `backendCreate`. **Does not create a QNN context/session** — the validation path does not need one. Use `GTEST_SKIP()` when the SDK is unavailable |
| Needs a real QNN context/session, graph operations | **No helper today.** Please raise it — we need a fixture-shared session (avoid rebuilding per test) before adding such tests |
| Needs a real `OrtGraph` or `Ort::Logger` object | **Not currently possible** — public ORT headers are insufficient and private ORT headers are forbidden. Redesign the test to remove this dependency |

**Fake graph infrastructure (`qnn_fake_ort_graph.h`)**

ORT's graph types (`OrtGraph`, `OrtNode`, `OrtValueInfo`, etc.) are opaque C handles — the EP
never dereferences these pointers directly, only passes them to `OrtApi` function pointers.
This means tests can substitute lightweight POD structs (`FakeNode`, `FakeValueInfo`,
`FakeGraph`, `FakeOrtValue`) and install stub lambdas that cast back to the fake type:

```
Test:  FakeNode dq{"dq", "DequantizeLinear", "", 13, {&input}, {}};
       passes dq.AsNode() [= reinterpret_cast<const OrtNode*>(&dq)] to EP code
         ↓
EP:    api.Node_GetOperatorType(node, &out)   // EP never dereferences `node`
         ↓
Stub:  reinterpret_cast<const FakeNode*>(node)->op_type  →  "DequantizeLinear"
```

The pointer round-trips safely because only the original type (`FakeNode*`) is used to
read memory — the opaque handle is just a passthrough token.

| Type | Acts as | Key detail |
|------|---------|------------|
| `FakeValueInfo` | `OrtValueInfo*`, `OrtTypeInfo*`, `OrtTensorTypeAndShapeInfo*` | One struct serves three handle roles |
| `FakeOrtValue` | `OrtValue*`, `OrtTensorTypeAndShapeInfo*` | First 3 fields layout-compatible with `FakeValueInfo` (verified by `static_assert`) |
| `FakeNode` | `OrtNode*` | Holds input/output `FakeValueInfo*` vectors |
| `FakeGraph` | `OrtGraph*` | Owns nodes; observes inputs/outputs/initializers |

`InstallFakeGraphApiStubs(api)` installs all stubs at once. Override individual stubs
afterward for test-specific behaviour (e.g., `api.ValueInfo_GetValueProducer = ...`).

For tests that use `Ort::ConstNode` wrappers (which call `Ort::GetApi()` internally),
wrap with `OrtGlobalApiOverride` from `qnn_unit_test_utils.h` to redirect the global API.

**Constraints — common traps to avoid**
- **No private ORT headers.** Only the public C API (`onnxruntime_c_api.h`) and the EP's own headers under `core/providers/qnn/` are allowed. ORT's internal source tree (`core/graph/...`, `core/framework/...`) and ORT's internal test infrastructure (`test/util/include/...`) are off-limits.
- **No new cmake include paths** pointing into private ORT source — the linter rejects these.
- **`StubBackendManager` reaches `QnnBackendManager`'s private members.** `QnnModelWrapper` takes a `const QnnBackendManager&`, so the QNN interface / handles / backend type / HTP arch have no public setter, and `core/providers/qnn/` is not modified for testing. The helper uses the explicit-instantiation idiom — access checking is not performed on an explicit instantiation's template arguments ([temp.spec]/6), so it is conforming C++ rather than a `#define private public` ODR violation. It names private members directly, so it must be updated if they are renamed or retyped; prefer a public setter (e.g. `SetQnnBackendType()`) whenever one exists.
- **`OrtApi` stub lambdas are `noexcept`.** Never call `assert`, `abort`, or `ORT_ENFORCE` inside — they terminate the process instead of failing the test. Document invariants in a comment.
- **Reference parameters need stable lvalues.** Some EP types store constructor args as const references. Passing a literal (e.g., `nullptr`, a temporary) creates an object that dies right after the call — the stored reference then dangles. Always pass a named local or member variable, even when the intended value is `nullptr`. `QnnBackendManager` also keeps a pointer to its `Ort::Logger`, so declare the logger *before* any `StubBackendManager` that consumes it.
- **Stub only what your test path exercises.** Pre-stubbing entire APIs (every `OrtApi` / QNN function pointer, default return values everywhere) hides which call site actually fired and makes failures harder to diagnose. If an unstubbed pointer is hit at runtime, treat it as a signal and add the stub case-by-case.

**Coverage target**
- Aim for **≥90% line coverage and 100% function coverage** on the source file under test.
- We understand that certain scenarios (e.g., platform-dependent logic, error-handling paths that need real failures from external systems) may be hard to fully cover. In such cases, a reasonable explanation in the PR description is sufficient.
- **Default verification**: read the overall coverage report produced by `coverage_linux_x86_64` (`build/linux-x86_64/RelWithDebInfo/coverage/index.html`). If your new test raises the target file's line / function numbers, you're done.
- **Unit-only verification (optional, for coverage-gap-filling work)**: if your task is to prove the unit tier alone covers the target — without integration tests inflating the numbers — re-run with the unit-only filter:

  ```bash
  bash qcom/scripts/linux/generate_coverage.sh \
    --build-dir=build/linux-x86_64 \
    --output-dir=build/linux-x86_64/RelWithDebInfo/coverage_unit_only \
    --test-filter='*QnnUnit_*'
  ```

**Verification checklist before review**
- [ ] `./onnxruntime_provider_test --gtest_filter="QnnUnit_*"` — all green
- [ ] Overall coverage (`coverage_linux_x86_64`) shows the target file's numbers improving
- [ ] Release build (`build_ort_linux_x86_64`) still passes — confirms test-only code is correctly guarded
- [ ] `python qcom/build_and_test.py lint` clean

### Agent prompt template

Copy-paste the block below when asking Claude Code (or another agent) to add a unit test. The template is self-contained — the agent does not need additional context beyond the source file path you provide.

````
You are adding a function-level unit test to onnxruntime/test/providers/qnn/component/.

Target file: <path/to/source.cc>
New function(s) / behaviour to cover: <describe what the UT must exercise>

Policy (must follow):
1. Add the test to onnxruntime/test/providers/qnn/component/<source_basename>_test.cc.
   Create the file if it does not exist; wrap the entire body in:
     #if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
     ...
     #endif
2. Test suite: QnnUnit_<Component>Test. Test name: <Func>_<Scenario>_<Expected>.
3. Pick the lowest-cost mocking layer that works:
   - Pure logic: direct call, no fixture.
   - Needs OrtApi: local OrtApi stub{} + stub only the function pointers used.
   - Needs QnnModelWrapper: OpBuilderTestContext from qnn_unit_test_utils.h.
   - Needs QNN backend interface only: StubBackendManager from qnn_unit_test_utils.h +
     override the function pointers used (the wrapper reads them via QnnBackendManager).
   - Needs a real Qnn_BackendHandle_t: QnnRealHtpBackendContext + GTEST_SKIP if !IsValid().
     (This only creates a backend handle, NOT a QNN context/session.)
   - Needs a real QNN context/session OR real OrtGraph/Ort::Logger object: STOP and
     report — there is no helper for these today.
4. Forbidden:
   - Including any private ORT header (only public C API + core/providers/qnn/* allowed).
   - Adding new cmake include paths.
   - assert / abort / ORT_ENFORCE inside noexcept OrtApi stub lambdas.
   - Passing a literal (e.g., nullptr, a temporary) to a constructor parameter taken by
     const reference; use a named local or member variable as a stable lvalue.
5. Stub only what your test path exercises. Do not pre-stub entire APIs (every OrtApi /
   QNN function pointer, default returns everywhere) — it hides which call site fired and
   makes failures harder to diagnose.

Verification (run before reporting done):
- python qcom/build_and_test.py coverage_linux_x86_64
- ./build/linux-x86_64/RelWithDebInfo/onnxruntime_provider_test --gtest_filter="QnnUnit_*"  (must be green)
- python qcom/build_and_test.py lint  (must be clean)

Report back: number of tests added, whether all tests pass, any limitations encountered.
````

> **Note for coverage-gap-filling tasks** — if your goal is explicitly to raise a target file's coverage (rather than testing newly added code), additionally run the unit-only filter described in **Coverage target** above, and include the unit-only line / function coverage of the target file (before vs. after) in your report. The remaining policy is identical.

## Future direction

The infrastructure is designed to grow in two directions:

1. **Coverage gap filling** — for core components not yet covered at the unit tier (e.g., `qnn_backend_manager.cc`, `qnn_execution_provider.cc`), add targeted unit tests to cover paths that are difficult to reach through integration tests: error paths, edge cases, and internal branch logic. (`qnn_def.cc` and `qnn_model_wrapper.cc` already meet the ≥90% line / 100% function target via the test suites listed above; small follow-up patches to fill remaining branches are still welcome.)

2. **Op builder test migration** — op builders (`opbuilder/*.cc`) are currently covered by on-device integration tests, which are expensive to run and structurally limited in reaching component-level logic. Follow-up migration PRs should move dtype-dispatch and reject-path logic into this `component/` tier, with graph-structure and inference coverage handled by the sibling tiers. Coverage improvement is a natural outcome of this migration, but the primary driver is lower test cost and better component-level precision.

Coverage builds run in CI on every PR. Strict regression gating (failing PRs that drop coverage) is being rolled out in stages.
