# QNN EP Pipeline Integration Tests

## Why this directory exists

Tests in `onnxruntime/test/providers/qnn/` have historically been op-level accuracy
tests — they run a full ONNX model through the QNN EP and compare inference results
against the CPU EP. While valuable, they are coarse-grained: they exercise entire
operator pipelines rather than targeting specific internal code paths.

The `integration/` subdirectory introduces a separate tier: **targeted pipeline
integration tests** that check interactions or flows between EP components
(e.g. `ort_api.cc` and `qnn_model_wrapper.cc`) through a real ORT session. They
build minimal models inline via the ORT model editor API and use a real backend.
The tests support Linux and Windows non-minimal builds. The QNN SDK and matching
HTP execution environment must be available; a missing plugin or HTP device is
treated as a configuration error (hard failure) rather than a skip.

## How this differs from the other test tiers

| Tier | Directory | Backend required | What it targets |
|---|---|---|---|
| Component | `component/` | Optional (`libQnnHtp.so` for op validation only, no ORT session) | Function/component behavior, error handling, and op-builder validation |
| Op-builder snapshot | `snapshot/` | Real backend + QNN graph creation, no ORT session | QNN JSON graph structure produced by the op builder |
| Session snapshot | `session_snapshot/` | Real backend + ORT session initialization | QNN JSON graph after session initialization, optimization, and partitioning |
| Accuracy | `accuracy/` | Real backend + full session (compile + execute) | Numerical results and expected EP node assignment |
| **Pipeline integration** | **`integration/`** | Real backend + full session | Interactions or flows between EP components during initialization, compilation, or execution |
| Legacy | `qnn/` (root) or `legacy/` | Existing backend and platform requirements | Remaining legacy coverage; relocation preserves existing test behavior |

## Migration plan

Current migration work prioritizes HTP tests. Each scenario moves to the focused
tier that matches its validation purpose; op-level accuracy does not move to
Integration just because it uses a session. GPU migration is a later phase with
no fixed schedule.

Remaining legacy tests can stay in the root or `legacy/`. Moving a file to
`legacy/` preserves its suite names, filters, and CPU/GPU execution setup,
including existing platform guards and enabled/disabled states.

## Where to add new tests

**Choose by validation purpose:**

| Test type | Where to add |
|---|---|
| Interactions or flows between EP components through a real ORT session | **`integration/`** |
| Numerical results and expected EP node assignment | `accuracy/` |
| Function/component behavior, error handling, or op-builder validation without an ORT session | `component/` |
| QNN graph produced directly by an op builder (JSON golden) | `snapshot/` |
| QNN graph after ORT session initialization, optimization, and partitioning (JSON golden) | `session_snapshot/` |

Accuracy, Session Snapshot, and Integration all use ORT sessions. Classify the
test by its assertions, not by session creation or backend loading alone.

If a legacy file says its HTP tests have migrated, add new HTP scenarios to the
maintained focused test/spec paths listed in that file. Transition guidance for
tests still in the root does not override this rule. See the
[shared migration rules](../README.md#legacy-test-files).

One scenario may need several tiers. Reuse maintained shared specs from
`test_support/` and avoid repeating the same check in each tier.
See the [test-tier examples](../README.md#test-tier-examples) for concrete test references.

## Platform availability

These tests execute models through the QNN HTP backend. Linux x86-64 and Windows
x86-64 use the HTP emulator, while Linux AArch64 and Windows Arm64 require a real HTP
device. The source guard compiles this tier for non-minimal Linux (including Android)
and Windows builds. The Android validation route does not execute
`onnxruntime_provider_test`.
The standard Release test lanes execute the suite through `onnxruntime_provider_test`.

| Platform | Behavior |
|---|---|
| Linux x86-64 | HTP simulator (`libQnnHtp.so`) runs fully — compile + execute. **Primary CI platform.** |
| Linux AArch64 | Real HTP hardware via an NPU-type QNN EP device - compile + execute. |
| Windows x86-64 | HTP emulator (`QnnHtp.dll`) is selected through the CPU-type virtual QNN EP device. |
| Windows Arm64 | Real HTP hardware is selected through the NPU-type QNN EP device. |
| Windows Arm64EC | The test source is compiled, but the current CI lane does not run unit tests. |
| Android | Matches the Linux source guard, but its validation route does not execute `onnxruntime_provider_test`. |

On each enabled CI host the QNN SDK and matching HTP execution environment are
required. The fixture treats a missing EP plugin or HTP device as a **hard failure**
(CI configuration error), not a skip. The only automatic skips are a minimal build
with no `OrtModelEditorApi`, and a per-test failure of the QNN EP to compile its inline
model - no platform-specific `#ifdef` guards are needed inside test bodies.

## Adding new tests

### Shared utilities

Common helpers live in `qnn_test_utils.h` — include it from any integration test file
to reuse them instead of re-defining locally:

| Symbol | Purpose |
|---|---|
| `RegisteredQnnEp` | RAII helper that registers / unregisters the QNN EP plugin. |
| `MakeQnnHtpSessionOptions(ep, opts)` | Build `Ort::SessionOptions` targeting the QNN HTP backend; returns `false` when the device is unavailable. The fixture treats that as a hard failure (CI config error). |
| `MakeValueInfo1D / 2D / 3D / 4D` | Build `Ort::ValueInfo` for a tensor of the given rank, element type, and dimensions. |

### File structure

Add to an existing `*_test.cc` or create a new file following the same pattern. The
required guard is `#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))`.
Unlike `component/`, these files do **not** need `QNN_EP_INTERNAL_SYMBOL_ACCESS` because
they only use the public ORT C++ API, not EP-internal symbols.

Minimal template:

```cpp
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "onnxruntime_cxx_api.h"

#include "test/providers/qnn/integration/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

TEST_F(QnnInteg_OrtApiTest, MyFunction_MyScenario_ExpectedResult) {
  // Build a minimal inline model, create a session, run it.
  // The fixture (QnnInteg_OrtApiTest) already sets up the HTP backend; a missing
  // SDK on the test host is a hard failure (CI config error). Have the test body
  // GTEST_SKIP() only if the QNN EP cannot compile the model.
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && (defined(__linux__) || defined(_WIN32))
```

### Verification checklist before review

- [ ] `./onnxruntime_provider_test --gtest_filter="QnnInteg_*"` — all green
- [ ] `python qcom/build_and_test.py lint` — clean

## Test suite naming

Tests in this directory use the `QnnInteg_` prefix:

```
QnnInteg_<Component>Test.<Function>_<Scenario>_<ExpectedResult>
```

Example: `QnnInteg_OrtApiTest.QDQGroup_CoversGetQDQIODefs`

Snapshot-gated routing is optional. A participating suite uses
`QnnInteg_<group>_Integration[_<variant>]Test`, with the same logical group,
variant, full case name and instantiation prefix as its single Snapshot partner.
General Integration suites keep their names and run normally; an opt-in name
without an exact partner also runs. A trusted Snapshot match and compatible
golden/version metadata are required to skip. See the
[routing contract](../../../../../qcom/scripts/all/snapshot_routing_result.md#integration-routing-opt-in)
for exact pairing, ambiguous names, platform scope and full-run options.

## Running the tests

```bash
# Linux: run only pipeline integration tests.
./onnxruntime_provider_test --gtest_filter="QnnInteg_*"

# Linux: run all tests in the provider test binary.
./onnxruntime_provider_test
```

```powershell
# Windows x86_64: the HTP emulator is exposed as a CPU-type virtual device.
# The standard Windows test runner already sets this environment variable.
$env:ORT_QNN_ENABLE_CPU_BACKEND = "1"
.\onnxruntime_provider_test.exe --gtest_filter="QnnInteg_*"
```

Windows and Linux ARM64 retain their existing CTest execution. Linux x86
internal-symbol validation and coverage partition Integration into ordinary
unpaired execution and Snapshot-gated paired execution; each case has one owner.
Registered Integration tests need no separate filter-only CI job. A missing
required QNN SDK, plugin, or HTP device is a hard CI configuration failure; individual
tests use `GTEST_SKIP()` only when the QNN EP cannot compile their inline model.

## Current test suites

| File | Suite | EP internal code path covered |
|---|---|---|
| `ort_api_test.cc` | `QnnInteg_OrtApiTest` | `ort_api.cc`: `GetQDQIODefs` + QDQ `OrtNodeUnit` ctor, standalone DequantizeLinear / QuantizeLinear branches, and `OrtNodeAttrHelper` found-paths (int64/int64s/float/int32/int32-vec across several opsets) |
