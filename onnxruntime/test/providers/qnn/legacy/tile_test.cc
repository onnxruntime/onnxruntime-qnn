// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Legacy Tile HTP tests have migrated to the focused test infrastructure.
// Prefer the focused test tiers for new coverage, including GPU scenarios.
// Add numerical GPU tests to the corresponding accuracy/ test file,
// using a separate GPU suite and backend options.
// Maintain existing legacy cases here until migration or retirement.
// If a new case cannot yet run in the focused infrastructure, document
// the limitation and migration follow-up for its temporary addition here.
// See test/providers/qnn/README.md for test placement guidance.
// Only the existing CPU tests remain here.
// These CPU tests stay enabled until their separate retirement.
// Add HTP scenarios to:
//   test_support/builder/opbuilder/tile/tile_specs.h
// and extend the focused Tile tests under test/providers/qnn/:
//   component/builder/opbuilder/tile_op_test.cc
//   snapshot/builder/opbuilder/tile_test.cc
//   accuracy/builder/opbuilder/tile_test.cc
// For new GPU accuracy coverage, also use:
//   accuracy/builder/opbuilder/tile_test.cc
// Add a separate GPU suite/specs and GPU backend options there. The current
// Tile QDQ suite/specs and Snapshot helpers support HTP only; GPU Snapshot
// support requires a separate follow-up.

#if !defined(ORT_MINIMAL_BUILD)

#include <string>

#include "test/providers/qnn/qnn_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// Runs a model with a Tile operator on the QNN CPU backend. Checks the graph node assignment
// and that inference outputs for QNN EP and CPU EP match.
template <typename DataType>
static void RunTileTestOnCPU(const TestInputDef<DataType>& input_def,
                             const TestInputDef<int64_t>& repeats_def,
                             ExpectedEPNodeAssignment expected_ep_assignment,
                             int opset = 13) {
  ProviderOptions provider_options;

  provider_options["backend_type"] = "cpu";

  RunQnnModelTest(BuildOpTestCase<DataType, int64_t>("Tile_node", "Tile", {input_def}, {repeats_def}, {}),
                  provider_options,
                  opset,
                  EPVerificationParams{expected_ep_assignment});
}

// Test that Tile with a dynamic repeats input is not supported by QNN EP.
TEST_F(QnnCPUBackendTests, Tile_DynamicRepeats_Unsupported) {
  RunTileTestOnCPU(TestInputDef<float>({2, 2}, false, {1.0f, 2.0f, 3.0f, 4.0f}),
                   TestInputDef<int64_t>({2}, false /* is_initializer */, {1, 2}),
                   ExpectedEPNodeAssignment::None);  // Should not be assigned to QNN EP.
}

// Test that Tile with rank 4 float input.
TEST_F(QnnCPUBackendTests, Tile_F32_Rank4) {
  std::vector<float> input_data = {-4.0f, -3.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
  RunTileTestOnCPU(TestInputDef<float>({1, 2, 2, 2}, false, input_data),
                   TestInputDef<int64_t>({4}, true /* is_initializer */, {1, 2, 1, 1}),
                   ExpectedEPNodeAssignment::All);
}

}  // namespace test
}  // namespace onnxruntime
#endif  // !defined(ORT_MINIMAL_BUILD)
