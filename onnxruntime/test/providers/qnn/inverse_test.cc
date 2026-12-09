// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include <cassert>
#include <string>

#include "test/providers/qnn/infra/inverse_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

//
// CPU tests:
//

TEST_F(QnnCPUBackendTests, Inverse_2d_test) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Inverse_3d_test) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{5, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({5, 2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All);
}

TEST_F(QnnCPUBackendTests, Inverse_4d_test) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{1, 5, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({1, 5, 2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)
//
// HTP tests:
//

TEST_F(QnnHTPBackendTests, Inverse_2d) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All,
                        1e-3f,
                        "htp");
}

TEST_F(QnnHTPBackendTests, Inverse_3d) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{10, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({10, 2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All,
                        1e-3f,
                        "htp");
}

TEST_F(QnnHTPBackendTests, Inverse_4d) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{1, 10, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -100.0f, 100.0f);

  RunInverseTest<float>({TestInputDef<float>({1, 10, 2, 2}, false, input_vector)},
                        {},
                        ExpectedEPNodeAssignment::All,
                        1e-3f,
                        "htp");
}

TEST_F(QnnHTPBackendTests, Inverse_qdq_2d) {
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -10.0f, 10.0f);

  RunQDQInverseOpTest<uint8_t>(TestInputDef<float>({2, 2}, false, input_vector),
                               {},
                               ExpectedEPNodeAssignment::All);
}

TEST_F(QnnHTPBackendTests, Inverse_qdq_3d) {
#if defined(_M_ARM64) || defined(_M_ARM64EC)
  // output_range=0.31888091564178467, tolerance=0.40000000596046448%.
  // Expected val (f32@CPU_EP): 0.069747790694236755
  // qdq@QNN_EP val: 0.067527718842029572 (err: 0.0022200718522071838, err/output_range: 0.69620716571807861%)
  // qdq@CPU_EP val: 0.070028752088546753 (err: 0.00028096139430999756, err/output_range: 0.088108561933040619%)
  QDQTolerance tolerance = QDQTolerance(0.008f);  // 2x of default 0.4%
#else
  QDQTolerance tolerance = QDQTolerance();  // Default 0.4%
#endif
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{10, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -10.0f, 10.0f);

  RunQDQInverseOpTest<uint8_t>(TestInputDef<float>({10, 2, 2}, false, input_vector),
                               {},
                               ExpectedEPNodeAssignment::All,
                               tolerance);
}

TEST_F(QnnHTPBackendTests, Inverse_qdq_4d) {
#if defined(_M_ARM64) || defined(_M_ARM64EC)
  // output_range=0.31888091564178467, tolerance=0.40000000596046448%.
  // Expected val (f32@CPU_EP): 0.069747790694236755
  // qdq@QNN_EP val: 0.067527718842029572 (err: 0.0022200718522071838, err/output_range: 0.69620716571807861%)
  // qdq@CPU_EP val: 0.070028752088546753 (err: 0.00028096139430999756, err/output_range: 0.088108561933040619%)
  QDQTolerance tolerance = QDQTolerance(0.008f);
#else
  QDQTolerance tolerance = QDQTolerance();  // Default 0.4%
#endif
  RandomValueGenerator rand_gen_{std::optional<RandomValueGenerator::RandomSeedType>{2345}};
  const std::vector<int64_t> input_shape{1, 10, 2, 2};
  auto input_vector = rand_gen_.Uniform<float>(input_shape, -10.0f, 10.0f);

  RunQDQInverseOpTest<uint8_t>(TestInputDef<float>({1, 10, 2, 2}, false, input_vector),
                               {},
                               ExpectedEPNodeAssignment::All,
                               tolerance);
}
#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

}  // namespace test
}  // namespace onnxruntime
#endif  // !defined(ORT_MINIMAL_BUILD)
