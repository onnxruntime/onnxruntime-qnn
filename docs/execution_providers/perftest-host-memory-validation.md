# Validating perftest host memory import

`--plugin_ep_import_host_memory` imports inputs and static numeric outputs once,
before the timed runs. Numeric support depends on both ORT Core and the selected
importer. The QNN importer currently rejects complex types, FLOAT8E8M0, and
FLOAT4E2M1 even though perftest can calculate their storage size. A successful
host-allocation capability check does not guarantee support for every tensor type.

Host memory import currently requires Windows on Snapdragon with the HTP (NPU)
device. The QNN EP provides an external resource importer only in Windows builds;
on Linux and Android it does not, so the option fails its capability check there.
The QNN GPU device imports only D3D12 resources, not host allocations, so selecting
it also fails the capability check. The commands below are therefore Windows
commands for the NPU device.

Binding and latency measurements do not establish output correctness. The
following focused check uses an instrumented test build to compare the actual
imported float32 output against `input + 2`. Run both generated and loaded inputs
on the target HTP device. This procedure supplies a numerical check; it does not
record a device test pass until the instrumented executable has run successfully.

Create two identical models, with test data only for the loaded-input case:

```python
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

shape = [1, 8193]  # Odd element count and a buffer size that requires page rounding.
# Multiples of 2**-8 in [-1, 1]: X and X + 2 are exactly representable in FP16.
x = (((np.arange(shape[1]) % 513) - 256) / 256).astype(np.float32).reshape(shape)
graph = helper.make_graph(
    [helper.make_node("Add", ["X", "two"], ["Y"])],
    "host_import_add",
    [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)],
    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)],
    [numpy_helper.from_array(np.full(shape, 2, dtype=np.float32), "two")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)
for case in ("generated", "loaded"):
    root = Path("host-import-check") / case
    root.mkdir(parents=True, exist_ok=True)
    onnx.save(model, root / "model.onnx")
    if case == "loaded":
        data = root / "test_data_set_0"
        data.mkdir(exist_ok=True)
        (data / "input_0.pb").write_bytes(numpy_helper.from_array(x, "X").SerializeToString())
        (data / "output_0.pb").write_bytes(numpy_helper.from_array(x + 2, "Y").SerializeToString())
```

After the normal build has populated and patched `_deps/ort_core-src`, add this
block immediately before `timing.test_input_index = id;` in
`onnxruntime/test/perftest/ort_test_session.cc` **in that fetched source tree**.
Also add `#include <algorithm>` and `#include <cmath>`. Rebuild the
`onnxruntime_perf_test` target without repopulating its source. Keep this
instrumentation in the validation build only. It reads the tensors used by the run,
checks the numerical result after timing, and fails if host import was not selected.

The check must allow for HTP precision. On QAIRT 2.35 and later, HTP computes
float32 graphs with FP16 arithmetic, even with `enable_htp_fp16_precision|0`, so a
float32 reference with a fixed tolerance such as 1e-5 rejects correct results. Converting `X` and the sum to FP16 each introduces at most
one FP16 unit in the last place, so each element is checked against `2^-10 * (|x| + |expected|)`. That
bound also covers truncating conversion. The loaded data are exact in FP16 and
should report `max_abs_error=0`. Generated inputs from `-I` lie in [0, 5], where
the bound is at most 1.2e-2 and the FP16 error is at most about 3.9e-3. Changing
the constant to `3` gives an error of 1.0, far outside the bound, so the negative
control below still fails:

```cpp
  ORT_ENFORCE(host_memory_importer_ != nullptr, "Numerical check requires host import.");
  ORT_ENFORCE(input.size() == 1 && outputs_.size() == 1, "Expected the Add check model.");
  const auto input_info = input[0].GetTensorTypeAndShapeInfo();
  const auto output_info = outputs_[0].GetTensorTypeAndShapeInfo();
  ORT_ENFORCE(input_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  output_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  input_info.GetShape() == std::vector<int64_t>({1, 8193}) &&
                  output_info.GetShape() == input_info.GetShape(),
              "Expected float32 tensors with shape [1, 8193].");
  const float* x = input[0].GetTensorData<float>();
  const float* y = outputs_[0].GetTensorData<float>();
  float max_abs_error = 0.0f;
  for (size_t i = 0; i < input_info.GetElementCount(); ++i) {
    const float expected = x[i] + 2.0f;
    const float error = std::abs(y[i] - expected);
    // Two FP16 roundings (input, sum), each at most one FP16 ulp.
    const float tolerance = std::ldexp(std::abs(x[i]) + std::abs(expected), -10);
    ORT_ENFORCE(std::isfinite(y[i]) && error <= tolerance,
                "Imported output mismatch at ", i, ": expected ", expected, ", got ", y[i],
                ", tolerance ", tolerance);
    max_abs_error = std::max(max_abs_error, error);
  }
  fprintf(stdout, "HOST_IMPORT_NUMERICAL_PASS input_set=%zu elements=8193 max_abs_error=%g\n",
          id, max_abs_error);
```

On the Windows on Snapdragon target, list the plugin EP devices and note the
index of the QNN EP device with type NPU:

```bat
onnxruntime_perf_test.exe --plugin_ep_libs "QNNExecutionProvider|onnxruntime_providers_qnn.dll" --list_ep_devices
```

Then run both cases from `cmd`, replacing `<npu_index>` with that index:

```bat
onnxruntime_perf_test.exe ^
  --plugin_ep_libs "QNNExecutionProvider|onnxruntime_providers_qnn.dll" ^
  --plugin_eps QNNExecutionProvider ^
  --plugin_ep_options "backend_path|QnnHtp.dll" ^
  --select_ep_devices <npu_index> --plugin_ep_import_host_memory ^
  -C "session.disable_cpu_ep_fallback|1" ^
  -m times -r 2 -I -S 17 host-import-check\generated\model.onnx

onnxruntime_perf_test.exe ^
  --plugin_ep_libs "QNNExecutionProvider|onnxruntime_providers_qnn.dll" ^
  --plugin_eps QNNExecutionProvider ^
  --plugin_ep_options "backend_path|QnnHtp.dll" ^
  --select_ep_devices <npu_index> --plugin_ep_import_host_memory ^
  -C "session.disable_cpu_ep_fallback|1" ^
  -m times -r 2 host-import-check\loaded\model.onnx
```

Require exit code zero and `HOST_IMPORT_NUMERICAL_PASS` in both logs, with
`max_abs_error=0` for the loaded case. As a negative control, replace the model's
constant with `3` and confirm the unchanged check fails with an imported-output
mismatch. Restore the original model before collecting successful results.

Record the QNN EP revision, ORT Core version, instrumentation diff, executable and
model hashes, SDK version, target architecture, commands, and complete logs with
each result. Older binding measurements are separate evidence; they are not
numerical passes for a newer revision. Do not use instrumented runs as latency
benchmarks. Additional type coverage should use importer-supported identity models
with odd packed element counts and compare the imported tensor's logical bytes
against the loaded input; backend-rejected types should fail during setup.
