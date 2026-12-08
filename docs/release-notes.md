# ONNX Runtime QNN Execution Provider v2.9.40

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.30.0)<br>
**QAIRT SDK Compatibility:** 2.53.40<br>

This is a WinML-specific patch release built with QAIRT 2.53.40 and ORT 1.30.0. This version is **not available on PyPI, NuGet or Maven** and is only distributed through **WinML channels**.<br>

For the mainline release of ORT QNN EP, please use [v2.9.0](https://github.com/onnxruntime/onnxruntime-qnn/releases/tag/v2.9.0) which was built with QAIRT 2.53.0 and ORT 1.30.0 and is available on **PyPI, NuGet and Maven**<br>

## Op Translation Fixes

- **Unit-dimension Transpose** — Reverts the Transpose-to-Reshape workaround introduced in [#1036](https://github.com/onnxruntime/onnxruntime-qnn/pull/1036), restoring Transpose operations to address inference performance regressions. ([#1239](https://github.com/onnxruntime/onnxruntime-qnn/pull/1239))

**Full Changelog:** [rel-2.9.0...rel-2.9.40](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.9.0...rel-2.9.40)

---

---

# ONNX Runtime QNN Execution Provider v2.9.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.30.0)<br>
**QAIRT SDK Compatibility:** 2.53.0

```
pip install onnxruntime==1.30.0
pip install onnxruntime-qnn==2.9.0
```

## Dependency Upgrades and Packaging

- **QAIRT SDK 2.53.0** — Upgrades QAIRT SDK from 2.52.0 to 2.53.0.
- **ONNX Runtime Core 1.30.0** — Upgrades ONNX Runtime Core from 1.29.0 to 1.30.0. ([#973](https://github.com/onnxruntime/onnxruntime-qnn/pull/973))
- **Hexagon HTP v85 packaging (Linux only)** — Adds HTP v85 Skel and Stub libraries to Linux release artifacts. ([#1079](https://github.com/onnxruntime/onnxruntime-qnn/pull/1079), [#1084](https://github.com/onnxruntime/onnxruntime-qnn/pull/1084), [#1100](https://github.com/onnxruntime/onnxruntime-qnn/pull/1100))

## New Ops and Fusions

- **SequenceAt** and **SequenceLength** — Adds SequenceAt and SequenceLength as node group fusions. ([#924](https://github.com/onnxruntime/onnxruntime-qnn/pull/924), [#1033](https://github.com/onnxruntime/onnxruntime-qnn/pull/1033))
- **Float Slice+Concat stem to SpaceToDepth** — Fuses the float Slice+Concat stem to SpaceToDepth, including the YOLO Focus ordering without Gather. ([#984](https://github.com/onnxruntime/onnxruntime-qnn/pull/984))
- **GroupNormalization QDQ groups** — Selects GroupNormalization QDQ node groups for fusion. ([#1072](https://github.com/onnxruntime/onnxruntime-qnn/pull/1072))
- **Scale into Softmax beta** — Fuses a single-element (non-scalar) scale into Softmax beta. ([#1002](https://github.com/onnxruntime/onnxruntime-qnn/pull/1002))
- **LayerNormFusion** — Supports FP16 constants and partial (core-only / gamma-only) fusion. ([#1007](https://github.com/onnxruntime/onnxruntime-qnn/pull/1007))
- **Rank6ToRank5Fusion** — Adds an S2D-permutation fallback and merge-first-two-dims handling. ([#998](https://github.com/onnxruntime/onnxruntime-qnn/pull/998))
- **RandomNormalLike (FP16)** — Supports native FP16 RandomNormalLike on HTP. ([#1042](https://github.com/onnxruntime/onnxruntime-qnn/pull/1042))
- **GatherND (BOOL)** — Supports BOOL GatherND on HTP. ([#1021](https://github.com/onnxruntime/onnxruntime-qnn/pull/1021))
- **Gemm LPBQ** — Supports LPBQ encodings for Gemm. ([#991](https://github.com/onnxruntime/onnxruntime-qnn/pull/991))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **`htp_context_init_acceleration` provider option** — Opts in to faster cached HTP context initialization on QAIRT SDK 2.47+, including external, embedded, multi-SoC, prepare-and-load and SSR loading paths. Disabled by default; enabling it can reduce concurrent inference performance. ([#1120](https://github.com/onnxruntime/onnxruntime-qnn/pull/1120))
- **HTP GroupQueryAttention** — Adds INT64 position-ID conversion and normalizes windows covering the full cache to full attention. Extended `attention_bias`, `local_window_size` and `sliding_window_cache` support is enabled only in builds using QAIRT SDK 2.53+ (QNN API 2.42+). HTP GQA requires an explicit HTP pin through Op Affinity and retains its documented performance and accuracy limitations. ([#988](https://github.com/onnxruntime/onnxruntime-qnn/pull/988))
- **`use_native_matmul` session config** — Adds a session config for native MatMul lowering. ([#821](https://github.com/onnxruntime/onnxruntime-qnn/pull/821))
- **Offline compilation with virtual devices** — Adds support for virtual devices to enable offline compilation. ([#896](https://github.com/onnxruntime/onnxruntime-qnn/pull/896))
- **HTP shared-memory allocator and data transfer** — Adds a factory-level allocator that can be created before a session, plus factory data transfer for shared memory. Zero-copy requires explicit shared-memory allocation/binding with `enable_htp_shared_memory_allocator=1`; default tensor allocations remain on host memory. ([#656](https://github.com/onnxruntime/onnxruntime-qnn/pull/656), [#979](https://github.com/onnxruntime/onnxruntime-qnn/pull/979), [#1073](https://github.com/onnxruntime/onnxruntime-qnn/pull/1073))
- **Windows ARM64EC support** — Enables multithreaded graph preparation, the CPU backend opt-in, the Genie pathway and file mapping on ARM64EC, and adds an ARM64EC architecture gate for GPU weight-sharing. ([#1052](https://github.com/onnxruntime/onnxruntime-qnn/pull/1052), [#1054](https://github.com/onnxruntime/onnxruntime-qnn/pull/1054), [#1053](https://github.com/onnxruntime/onnxruntime-qnn/pull/1053), [#1026](https://github.com/onnxruntime/onnxruntime-qnn/pull/1026), [#726](https://github.com/onnxruntime/onnxruntime-qnn/pull/726))
- **Genie** — Prioritizes the lm-executor use case and handles a missing backend extension file. ([#1038](https://github.com/onnxruntime/onnxruntime-qnn/pull/1038))
- **Mixed-precision QDQ bridging** — Bridges mismatched activation/output precision through Convert for QDQ ops, MatMul, LayerNorm and Gemm, and supports mixed-precision Convert to graph outputs. ([#881](https://github.com/onnxruntime/onnxruntime-qnn/pull/881), [#999](https://github.com/onnxruntime/onnxruntime-qnn/pull/999), [#1056](https://github.com/onnxruntime/onnxruntime-qnn/pull/1056), [#997](https://github.com/onnxruntime/onnxruntime-qnn/pull/997))
- **Constant folding** — Folds DQ→Q and Transpose to static tensors. ([#895](https://github.com/onnxruntime/onnxruntime-qnn/pull/895))
- **Early failure with CPU fallback disabled** — Fails early when nodes are unsupported and CPU fallback is disabled. ([#1028](https://github.com/onnxruntime/onnxruntime-qnn/pull/1028))
- **Input validation hardening** — Hardens integer parsing of provider/run options and validates cached context graph metadata, Einsum equations/ranks and LPBQ per-block int scales. ([#533](https://github.com/onnxruntime/onnxruntime-qnn/pull/533), [#941](https://github.com/onnxruntime/onnxruntime-qnn/pull/941), [#942](https://github.com/onnxruntime/onnxruntime-qnn/pull/942), [#982](https://github.com/onnxruntime/onnxruntime-qnn/pull/982))

## Op Translation Fixes

- **TopK** — Normalizes negative axes and validates axis bounds against input and output ranks before inserting transposes. ([#918](https://github.com/onnxruntime/onnxruntime-qnn/pull/918))
- **Gather / GatherBlockQuantized static indices** — Normalizes negative indices and validates bounds before converting INT64 indices to INT32. Static out-of-range GatherBlockQuantized indices fall back to CPU to preserve ONNX zero-fill behavior. ([#909](https://github.com/onnxruntime/onnxruntime-qnn/pull/909))
- **LayerNormalization** — Lowers multi-axis LayerNormalization for HTP via reshape-flatten. ([#970](https://github.com/onnxruntime/onnxruntime-qnn/pull/970))
- **RMSNormalization** — Handles shapes outside native kernel support. ([#995](https://github.com/onnxruntime/onnxruntime-qnn/pull/995))
- **Expand** — Shrinks the ones tensor using QNN implicit broadcast. ([#1011](https://github.com/onnxruntime/onnxruntime-qnn/pull/1011))
- **Transpose** — Works around an HTP unit-dimension Transpose bug using Reshape. ([#1036](https://github.com/onnxruntime/onnxruntime-qnn/pull/1036))
- **GELU** — Works around a slow rank-3 HTP GELU layout. ([#1068](https://github.com/onnxruntime/onnxruntime-qnn/pull/1068))
- **Cast (uint8 → float32/float16)** — Fixes the HTP cast via decomposition. ([#1066](https://github.com/onnxruntime/onnxruntime-qnn/pull/1066))
- **Conv a16w16 on V68** — Rejects the unsupported configuration during `IsOpSupported`. ([#1051](https://github.com/onnxruntime/onnxruntime-qnn/pull/1051))
- **Attention decomposition** — Always emits `transpose_in0`/`transpose_in1` on the decomposed MatMuls. ([#1062](https://github.com/onnxruntime/onnxruntime-qnn/pull/1062))
- **DepthToSpace / SpaceToDepth** — Propagates per-tensor input quantization to the output and updates SpaceToDepth/ChannelShuffle fusion handling for ORT Core layout transformations. ([#971](https://github.com/onnxruntime/onnxruntime-qnn/pull/971), [#857](https://github.com/onnxruntime/onnxruntime-qnn/pull/857))

## Bug Fixes

- **Provider-only profiling** — Serializes access to shared profiling handles during parallel graph preparation, preventing intermittent event extraction failures. ([#1083](https://github.com/onnxruntime/onnxruntime-qnn/pull/1083))
- **Prepare-only ETW callbacks** — Fixes callback lifetime handling in prepare-only sessions. ([#1097](https://github.com/onnxruntime/onnxruntime-qnn/pull/1097))
- **Async context callbacks** — Fixes async context callback lifetime races and synchronizes DMA callback mappings. ([#839](https://github.com/onnxruntime/onnxruntime-qnn/pull/839), [#1013](https://github.com/onnxruntime/onnxruntime-qnn/pull/1013))
- **Graph prepare completion** — Fixes the graph prepare completion barrier. ([#917](https://github.com/onnxruntime/onnxruntime-qnn/pull/917))
- **Node group fusion rollback** — Rolls back state after a failed fusion validation. ([#1041](https://github.com/onnxruntime/onnxruntime-qnn/pull/1041))

**Full Changelog:** [rel-2.8.0...rel-2.9.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.8.0...rel-2.9.0)

## Contributors

This release includes contributions from:

[Ankur Shukla](https://github.com/ankus-qti), [Ashima Jain](https://github.com/qti-ashimaj), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Chun-Chih Teng](https://github.com/qti-chuteng), [Chung-Ho Wu](https://github.com/chunghow-qti), [Hua-Yu Chou](https://github.com/huaychou), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Min Fong Hong](https://github.com/minfhong-qti), [Pranjal Singh Thakur](https://github.com/pratha-qti), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Tzu-Hsuan Wei](https://github.com/tzuhsuanwei), [Vineeth Jatoth](https://github.com/vjatoth-qti), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo)

---

---

# ONNX Runtime QNN Execution Provider v2.8.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.29.0)<br>
**QAIRT SDK Compatibility:** 2.52.0

```
pip install onnxruntime==1.29.0
pip install onnxruntime-qnn==2.8.0
```

## New Ops and Fusions

- **QTI AISW block operators** — Added plugin plumbing and op support for QTI AISW block operators. ([#910](https://github.com/onnxruntime/onnxruntime-qnn/pull/910), [#911](https://github.com/onnxruntime/onnxruntime-qnn/pull/911))
- **Flatten-led Gemm fusions** — Fuses supported Flatten-led Gemm patterns and emits warnings for unsupported groups. ([#905](https://github.com/onnxruntime/onnxruntime-qnn/pull/905))
- **SpaceToDepth stem fusion** — Adds QDQ-aware strided Slice+Concat stem fusion for SpaceToDepth. ([#820](https://github.com/onnxruntime/onnxruntime-qnn/pull/820))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **Multi-core NPU support** — Adds QNN EP support for multi-core NPU execution. ([#790](https://github.com/onnxruntime/onnxruntime-qnn/pull/790))
- **ORT profiling timeline support** — Adds ORT profiling timeline integration for QNN EP events. ([#767](https://github.com/onnxruntime/onnxruntime-qnn/pull/767))
- **Cross-device preparation on WoS** — Enables preparing QNN contexts on one Windows-on-Snapdragon device and running on another. ([#771](https://github.com/onnxruntime/onnxruntime-qnn/pull/771))
- **SoC model to HTP architecture mapping** — Adds SoC model mapping to select the corresponding HTP architecture. ([#830](https://github.com/onnxruntime/onnxruntime-qnn/pull/830))
- **Faster compiled-model session initialization** — Reuses the backend created during compatibility validation when loading EPContext models, avoiding a duplicate backend setup. ([#1006](https://github.com/onnxruntime/onnxruntime-qnn/pull/1006))
- **Compiled-model encryption sample apps** — Wires the prepare and run encryption sample apps into the build. ([#799](https://github.com/onnxruntime/onnxruntime-qnn/pull/799))
- **UDO reference sample scripts** — Adds reference scripts for building and using UDO packages. ([#757](https://github.com/onnxruntime/onnxruntime-qnn/pull/757))

## Op Translation Fixes

- **Slice** — Handles safe zero-sized Slice outputs used by Slice-to-Concat patterns and validates initializer lengths before indexing. ([#875](https://github.com/onnxruntime/onnxruntime-qnn/pull/875))
- **Dynamic uint16 MatMul** — Gates dynamic uint16 MatMul conversion and increases the accepted U16-to-U8 quantization-error threshold to 15%. ([#793](https://github.com/onnxruntime/onnxruntime-qnn/pull/793), [#1030](https://github.com/onnxruntime/onnxruntime-qnn/pull/1030))
- **MatMulNBits** — Fixes padded zero-point handling. ([#856](https://github.com/onnxruntime/onnxruntime-qnn/pull/856))
- **Gemm absorbed-Reshape path** — Rejects dynamic bias in the absorbed Reshape to FullyConnected path instead of generating an invalid graph. ([#860](https://github.com/onnxruntime/onnxruntime-qnn/pull/860))
- **GRU with dynamic input shapes** — Rejects unsupported dynamic-shape GRU nodes during partitioning so they fall back to CPU instead of failing during QNN graph finalization. ([#872](https://github.com/onnxruntime/onnxruntime-qnn/pull/872))
- **RMSNormalization** — Decomposes broadcast-scale RMSNormalization as native RMSNorm plus scale for unsupported broadcast-scale cases. ([#854](https://github.com/onnxruntime/onnxruntime-qnn/pull/854))
- **InstanceNormalization** — Supports rank-5 InstanceNormalization by flattening to rank 4. ([#897](https://github.com/onnxruntime/onnxruntime-qnn/pull/897))
- **ScaleSoftmax** — Restricts the fusion to the last axis. ([#899](https://github.com/onnxruntime/onnxruntime-qnn/pull/899))
- **HardSigmoidMul fusion** — Fixes missing reversed Mul input ordering. ([#535](https://github.com/onnxruntime/onnxruntime-qnn/pull/535))

## Bug Fixes

- **SSR graph execute with EP context weight sharing** — Fixes and re-enables the SSRGraphExecuteEpContextWeightSharing test path. ([#732](https://github.com/onnxruntime/onnxruntime-qnn/pull/732))
- **Shared context singleton lifetime** — Fixes a stale SharedContext singleton leak. ([#822](https://github.com/onnxruntime/onnxruntime-qnn/pull/822))
- **Tensor and permutation validation** — Validates tensor indices during setup and ChannelShuffle permutations during translation. ([#913](https://github.com/onnxruntime/onnxruntime-qnn/pull/913), [#915](https://github.com/onnxruntime/onnxruntime-qnn/pull/915))
- **Android and Windows build fixes** — Fixes Android builds when `JAVA_HOME` points to JDK < 17 and fixes a Windows ARM64 debug unreachable-code warning. ([#814](https://github.com/onnxruntime/onnxruntime-qnn/pull/814), [#884](https://github.com/onnxruntime/onnxruntime-qnn/pull/884))

**Full Changelog:** [rel-2.7.0...rel-2.8.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.7.0...rel-2.8.0)

## Contributors

This release includes contributions from:

[Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [chunghow-qti](https://github.com/chunghow-qti), [Calvin Nguyen](https://github.com/quic-calvnguy), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Matthew Sinclair](https://github.com/qti-mattsinc), [Min Fong Hong](https://github.com/minfhong-qti), [Nischay Mamidi](https://github.com/qti-niscmami), [Pranjal Singh Thakur](https://github.com/pratha-qti), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Tzu-Hsuan Wei](https://github.com/tzuhsuanwei), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo)

---

---

# ONNX Runtime QNN Execution Provider v2.7.40

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.29.0)<br>
**QAIRT SDK Compatibility:** 2.51.40<br>

This is a WinML-specific patch release built with QAIRT 2.51.40 and ORT 1.29.0. This version is **not available on PyPI, NuGet or Maven** and is only distributed through **WinML channels**.<br>

For the mainline release of ORT QNN EP, please use [v2.7.0](https://github.com/onnxruntime/onnxruntime-qnn/releases/tag/v2.7.0) which was built with QAIRT 2.51.0 and ORT 1.29.0 and is available on **PyPI, NuGet and Maven**<br>

## Bug Fixes

- **ExternalResourceImporter D3D12 device creation** — Delayed the `D3D12CreateDevice` call in `ExternalResourceImporter` until memory or semaphore import is actually needed. This fixes WebNN conformance test timeouts caused by unnecessary device initialization overhead. ([#907](https://github.com/onnxruntime/onnxruntime-qnn/pull/907))
- **Deallocation of FastRPC buffers due to file mapping** - On systems where read-only import buffers are unsupported, memory can be allocated in NPU memory space and never deallocated. Allocated buffers will now be added to a container and deallocated on failed QNN context creation in this situation. ([#929](https://github.com/onnxruntime/onnxruntime-qnn/pull/929))

**Full Changelog:** [rel-2.7.0...rel-2.7.40](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.7.0...rel-2.7.40)

## Contributors

This release includes contributions from:

[Matthew Sinclair](https://github.com/qti-mattsinc),
[Calvin Nguyen](https://github.com/quic-calvnguy)

---

---

# ONNX Runtime QNN Execution Provider v2.7.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.29.0)<br>
**QAIRT SDK Compatibility:** 2.51.0

```
pip install onnxruntime==1.29.0
pip install onnxruntime-qnn==2.7.0
```

## New Ops and Fusions

- **ArrayFeatureExtractor** ([#710](https://github.com/onnxruntime/onnxruntime-qnn/pull/710))
- **MaxRoiPool** ([#542](https://github.com/onnxruntime/onnxruntime-qnn/pull/542))
- **QLinearConv** ([#494](https://github.com/onnxruntime/onnxruntime-qnn/pull/494))
- **Swish** ([#777](https://github.com/onnxruntime/onnxruntime-qnn/pull/777))
- **MatMul+Add+Relu QDQ node group fusion** ([#694](https://github.com/onnxruntime/onnxruntime-qnn/pull/694))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **`prepare_and_load` session option** — Compiles and reloads the QNN context in a single ORT session, letting large models bypass the JIT flow's single process-domain memory limit. ([#517](https://github.com/onnxruntime/onnxruntime-qnn/pull/517))
- **HTP Graph Splitting** — New provider options split large single-core LLM graphs into independently-prepareable sub-graphs, cutting context preparation time. Requires QAIRT SDK 2.49+. ([#645](https://github.com/onnxruntime/onnxruntime-qnn/pull/645), [#801](https://github.com/onnxruntime/onnxruntime-qnn/pull/801))
- **`htp_reused_io_limit_mb` provider option** — Lets applications specify reused I/O buffer size, avoiding an inflated memory estimate that can prevent a context from loading. ([#752](https://github.com/onnxruntime/onnxruntime-qnn/pull/752))
- **`enable_htp_matmul_lut` session option** — Opt-out for the HTP MatMul LUT kernel optimization, on by default on QAIRT 2.51+. ([#807](https://github.com/onnxruntime/onnxruntime-qnn/pull/807))
- **EPContext binary encryption** — ORT 1.28 read/write callbacks let applications encrypt/decrypt the compiled context binary at rest. ([#647](https://github.com/onnxruntime/onnxruntime-qnn/pull/647))
- **Automatic UDO custom-op domain registration** — Domains are registered via factory hooks from the `ORT_QNN_CUSTOM_OP_DOMAINS` environment variable, no manual `Ort::CustomOpDomain` needed. ([#770](https://github.com/onnxruntime/onnxruntime-qnn/pull/770))
- **Native QNN RoPE op** — RotaryEmbedding now lowers to the native HTP `QNN_OP_ROTARY_EMBEDDING` kernel instead of a multi-op decomposition. ([#659](https://github.com/onnxruntime/onnxruntime-qnn/pull/659))
- **Variadic Sum/Max/Min** — Now accept more than 2 inputs instead of falling back to CPU EP. ([#687](https://github.com/onnxruntime/onnxruntime-qnn/pull/687))
- **GRU quantized execution on HTP** — Genuine quantized (uint8 / native uint16) GRU now runs on HTP, with fp32 fallback on QNN for unsupported configs instead of a hard CPU fallback. ([#721](https://github.com/onnxruntime/onnxruntime-qnn/pull/721))
- **HTP native block quantization (BQ) for Conv and MatMulNBits** — Routes block-quantized weights to the HTP native BQ kernel when supported (QAIRT SDK 2.51+), avoiding an extra activation convert step. ([#604](https://github.com/onnxruntime/onnxruntime-qnn/pull/604))
- **Faster 2D initializer transpose** — Cache-tiled transposition speeds up ONNX→QNN lowering of weights; reduces LLM session creation time by up to ~33%. ([#791](https://github.com/onnxruntime/onnxruntime-qnn/pull/791))
- **Constant-only graphs on GPU** — QNN GPU backend now accepts graphs with zero runtime inputs, fixing several WebNN conformance failures. ([#795](https://github.com/onnxruntime/onnxruntime-qnn/pull/795))
- **Relaxed HTP arch compatibility check** — Loosens the compatibility check for existing recipes when `htp_arch` is explicitly specified. ([#806](https://github.com/onnxruntime/onnxruntime-qnn/pull/806))
- **Build-time minimum ORT API version check** — Replaces a hardcoded version floor with a build-generated macro and a lint gate that catches silent drift. ([#487](https://github.com/onnxruntime/onnxruntime-qnn/pull/487))

## Op Translation Fixes

- **Clip** — GPU backend now clamps `+/-infinity` min/max bounds to finite floats instead of failing. ([#761](https://github.com/onnxruntime/onnxruntime-qnn/pull/761))
- **Dynamic uint16 MatMul/FullyConnected** — Fixed the symmetric-encoding check so an already-symmetric input no longer gets an unnecessary `Convert`. ([#765](https://github.com/onnxruntime/onnxruntime-qnn/pull/765), [#780](https://github.com/onnxruntime/onnxruntime-qnn/pull/780))
- **RMSNorm (HTP)** — Nonnegative per-tensor INT16 gamma is now re-encoded as UINT16 before HTP validation, which previously rejected it. ([#773](https://github.com/onnxruntime/onnxruntime-qnn/pull/773))
- **Reciprocal (FP16)** — Fixed a static-tensor data-length mismatch by serializing the constant divisor at the correct FP16 width. ([#733](https://github.com/onnxruntime/onnxruntime-qnn/pull/733))
- **Cast (fp32→bool, HTP v79+)** — Rewrites the cast as `Sign → Abs → Cast` to work around `NotEqual(x, 0.0f)` misbehaving on HTP v79+. ([#735](https://github.com/onnxruntime/onnxruntime-qnn/pull/735))
- **Sub-byte (INT4/INT2) constant folding** — Fixed negative 4-bit/2-bit weights decoding incorrectly, recovering a large accuracy regression on a w4a16 model. ([#728](https://github.com/onnxruntime/onnxruntime-qnn/pull/728))
- **Slice (BOOL, HTP)** — BOOL input/output is now supported, avoiding a hard failure when CPU fallback is disabled. ([#695](https://github.com/onnxruntime/onnxruntime-qnn/pull/695))
- **Gemm (broadcast bias)** — A bias broadcast QNN can't represent as a single value per channel now lowers to `FullyConnected + ElementWiseAdd` instead of being rejected. ([#741](https://github.com/onnxruntime/onnxruntime-qnn/pull/741))

## Bug Fixes

- **Backend library load check** — Fixed a crash when a backend library fails its API version check on a second load attempt. ([#588](https://github.com/onnxruntime/onnxruntime-qnn/pull/588))
- **QNN graph node name uniqueness** — Node names are now centrally reserved across the composed graph, fixing graph-compose failures on models with colliding node names. ([#734](https://github.com/onnxruntime/onnxruntime-qnn/pull/734))
- **SSR recovery file mapping** — SSR recovery now reuses the existing memory-mapped context binary, restoring a performance benefit that was silently lost after SSR on Windows ARM64. ([#677](https://github.com/onnxruntime/onnxruntime-qnn/pull/677))
- **`fp16_clamp_overflow` on context-binary load** — The option was silently ignored on the AOT context-binary path, causing NaN output on HTP v79+; now applied correctly. ([#718](https://github.com/onnxruntime/onnxruntime-qnn/pull/718))
- **UDO HTP op-package build (QAIRT 2.50)** — Fixed a missing HTP core include path needed by QAIRT 2.50's restructured headers. ([#772](https://github.com/onnxruntime/onnxruntime-qnn/pull/772))

**Full Changelog:** [rel-2.6.0...rel-2.7.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.6.0...rel-2.7.0)

## Contributors

This release includes contributions from:

[Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [chunghow-qti](https://github.com/chunghow-qti), [Calvin Nguyen](https://github.com/quic-calvnguy), [Chun-Chih Teng](https://github.com/qti-chuteng), [Chung-Ho Wu](https://github.com/chunghow-qti), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Min Fong Hong](https://github.com/minfhong-qti), [Nischay Mamidi](https://github.com/qti-niscmami), [Pranjal Singh Thakur](https://github.com/pratha-qti), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Tzu-Hsuan Wei](https://github.com/tzuhsuanwei), [WeiCheng Chang](https://github.com/weicheng-qti),  [Yathindra Kota](https://github.com/yath1), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo)

---

---

# ONNX Runtime QNN Execution Provider v2.6.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.27.0)<br>
**QAIRT SDK Compatibility:** 2.50.40

```
pip install onnxruntime==1.27.0
pip install onnxruntime-qnn==2.6.0
```

## Packaging

### Platform Support

| Package | Windows ARM64 | Windows ARM64 (ARM64x) | Windows x86_64 | Linux ARM64 | Linux x86_64 | Android ARM64 |
|---|---|---|---|---|---|---|
| Python Wheel | Inference | — | AOT compilation | Inference | AOT compilation | — |
| NuGet | - | Inference | — | — | — | — |
| ZIP | Inference | Inference | AOT compilation | — | AOT compilation | — |
| tgz | — | — | — | Inference | — | — |
| Maven | — | — | — | — | — | Inference |

## New Ops and Fusions

- **Attention** ([#651](https://github.com/onnxruntime/onnxruntime-qnn/pull/651))
- **Bernoulli** ([#709](https://github.com/onnxruntime/onnxruntime-qnn/pull/709))
- **Range** ([#331](https://github.com/onnxruntime/onnxruntime-qnn/pull/331))
- **CastLike** ([#690](https://github.com/onnxruntime/onnxruntime-qnn/pull/690))
- **Reshape-Transpose fusion** ([#666](https://github.com/onnxruntime/onnxruntime-qnn/pull/666))
- **L2Norm fusion** ([#589](https://github.com/onnxruntime/onnxruntime-qnn/pull/589))
- **ERF-based Gelu fusion** ([#648](https://github.com/onnxruntime/onnxruntime-qnn/pull/648))
- **SpaceToDepth RTR-only fusion** ([#629](https://github.com/onnxruntime/onnxruntime-qnn/pull/629))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **HTP SSR recovery** — The AOT `embed_mode=0` flow now transparently recovers from NPU subsystem restarts (`QNN_COMMON_ERROR_SYSTEM_COMMUNICATION`): the context is reloaded from the `.bin` file and inference retries with no application intervention. JIT and `embed_mode=1` flows surface the failure as `ORT_ENGINE_ERROR` for programmatic detection. ([#459](https://github.com/onnxruntime/onnxruntime-qnn/pull/459))
- **MatMulNBits int16 QDQ activations on HTP** — HTP now accepts `uint16`/`int16` QDQ activations for `MatMulNBits`, in addition to `float32`/`float16`. ([#675](https://github.com/onnxruntime/onnxruntime-qnn/pull/675))
- **Conv LPBQ encoding support** — Conv op builder now routes to HTP LPBQ (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`) kernels when `int16` activations with 4-bit symmetric block-quantized weights are present and `enable_block_quant_weight_optimization=1`. ([#483](https://github.com/onnxruntime/onnxruntime-qnn/pull/483))
- **LSTM unrolled at ORT by default** — Renamed session option `disable_htp_monolithic_lstm` → `enable_htp_monolithic_lstm` (default OFF). LSTM now unrolls per-timestep at ORT level by default; the HTP-native monolithic LSTM kernel is opt-in. ([#630](https://github.com/onnxruntime/onnxruntime-qnn/pull/630))
- **MCDM driver path via device-interface GUID** — In sandboxed/AppContainer environments where the `qcnspmcdm` service name is unresolvable, QNN EP now discovers the MCDM driver directory via the device-interface class GUID, with fallback to the previous service-name lookup. ([#691](https://github.com/onnxruntime/onnxruntime-qnn/pull/691))
- **Conv2d/Conv3d `reuse_sparse_indices` parameter** — Adds the `reuse_sparse_indices` parameter (set to `false` for standard ONNX Conv) to align with the native QNN Conv2D/Conv3D op definitions. ([#350](https://github.com/onnxruntime/onnxruntime-qnn/pull/350))

## Op Translation Fixes

- **RMSNorm** — Scale tensors with leading 1-dimensions (e.g. `[1, 1, 1024]` for `axis=-1`) are now squeezed to match QNN's `rank(gamma) == size(axes)` constraint, recovering nodes that previously fell back to CPU EP in transformer models. ([#674](https://github.com/onnxruntime/onnxruntime-qnn/pull/674))
- **Conv (QDQ)** — Float (non-quantized) bias is now accepted when forming the Conv QDQ node group; quantization is applied at graph build time. ([#481](https://github.com/onnxruntime/onnxruntime-qnn/pull/481))
- **Resize** — Added support for `tf_half_pixel_for_nn` coordinate transformation mode (mapped to `HALF_PIXEL`), avoiding CPU fallback. ([#287](https://github.com/onnxruntime/onnxruntime-qnn/pull/287))
- **SpaceToDepth fusion** — Fixed rejection when the intermediate Reshape shape has `-1` at the channel dimension; shape is now resolved from ValueInfo instead of the initializer. ([#635](https://github.com/onnxruntime/onnxruntime-qnn/pull/635))
- **Softplus** — Added to the QDQ-fusion unary op selector allowlist so quantized Softplus fuses correctly. ([#644](https://github.com/onnxruntime/onnxruntime-qnn/pull/644))
- **GatherBlockQuantize** — Fixed int4 weights not being routed to QNN GPU. ([#605](https://github.com/onnxruntime/onnxruntime-qnn/pull/605))
- **BatchNormalization** — Fixed crash/rejection when input and output quantization dtypes are mixed. ([#633](https://github.com/onnxruntime/onnxruntime-qnn/pull/633))
- **Pad** — Fixed out-of-bounds read in `OrtPadNodeGroupSelector::Check` when a Pad node has zero DQ inputs. ([#631](https://github.com/onnxruntime/onnxruntime-qnn/pull/631))

## Bug Fixes

- **QNN node creation** — Backend validation is now performed during `CreateQnnNode`, catching op config errors at partition time rather than at graph finalization. ([#672](https://github.com/onnxruntime/onnxruntime-qnn/pull/672))
- **Windows build** — Fixed MSVC 14.51 C4875 warning-as-error and upleveled numpy version in build tooling. ([#662](https://github.com/onnxruntime/onnxruntime-qnn/pull/662))
- **Build archive step** — Fixed `WinError 5` (access denied) caused by Windows symlinks under `_deps/` during packaging. ([#620](https://github.com/onnxruntime/onnxruntime-qnn/pull/620))

**Full Changelog:** [rel-2.5.0...rel-2.6.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.5.0...rel-2.6.0)

## Contributors

This release includes contributions from:

[Ashima Jain](https://github.com/qti-ashimaj), [Ankur Shukla](https://github.com/ankus-qti), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Cheng-Hsin Weng](https://github.com/qti-chenweng), [Chun-Chih Teng](https://github.com/qti-chuteng), [Chung-Ho Wu](https://github.com/chunghow-qti), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Ketan Dhakate](https://github.com/qti-kdhakate), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Nischay Mamidi](https://github.com/qti-niscmami), [Pranjal Singh Thakur](https://github.com/pratha-qti), [Sachin Jangid](https://github.com/sachjang-qti), [Shubham Patel](https://github.com/qti-shubham),  [Tirupathi Reddy T](https://github.com/tirupath-qti), [Yathindra Kota](https://github.com/yath1), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo), [Xia Han](https://github.com/xiha0704)
---

---

# ONNX Runtime QNN Execution Provider v2.5.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.26.0)<br>
**QAIRT SDK Compatibility:** 2.49.40

```
pip install onnxruntime==1.26.0
pip install onnxruntime-qnn==2.5.0
```

## Packaging

### Platform Support

| Package | Windows ARM64 | Windows ARM64 (ARM64x) | Windows x86_64 | Linux ARM64 | Linux x86_64 | Android ARM64 |
|---|---|---|---|---|---|---|
| Python Wheel | Inference | — | AOT compilation | Inference | AOT compilation | — |
| NuGet | - | Inference | — | — | — | — |
| ZIP | Inference | Inference | AOT compilation | — | AOT compilation | — |
| tgz | — | — | — | Inference | — | — |
| Maven | — | — | — | — | — | Inference |

## New Ops and Fusions

- **Shape** ([#510](https://github.com/onnxruntime/onnxruntime-qnn/pull/510))
- **ReduceLogSumExp** ([#463](https://github.com/onnxruntime/onnxruntime-qnn/pull/463))
- **QLinearMatMul** ([#467](https://github.com/onnxruntime/onnxruntime-qnn/pull/467))
- **NonMaxSuppression** ([#559](https://github.com/onnxruntime/onnxruntime-qnn/pull/559))
- **If** ([#409](https://github.com/onnxruntime/onnxruntime-qnn/pull/409))
- **Reshape-Gemm-Reshape(-Reshape) fusion** — Fuses `Reshape(ND→2D) → Gemm → [Reshape(2D→MD) → [Reshape(MD→PD)]]` into `QNN_OP_FULLY_CONNECTED` (+ `QNN_OP_RESHAPE`), matching the pattern ORT emits for ND matmul+add. ([#232](https://github.com/onnxruntime/onnxruntime-qnn/pull/232))
- **MatMul → Conv2D (1x1) for LPBQ** — Lowers `MatMul` to `QNN_OP_CONV_2D` with 1x1 weights when LPBQ encodings are present. ([#357](https://github.com/onnxruntime/onnxruntime-qnn/pull/357))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **QNN GPU weight sharing** — Extends weight sharing (previously HTP-only) to the QNN GPU backend, reducing per-session memory when multiple sessions share weights. ([#67](https://github.com/onnxruntime/onnxruntime-qnn/pull/67))
- **QNN context priority levels** — Extended from 4 to 8 levels, adding `NORMAL_LOW`, `HIGH_PLUS`, `CRITICAL`, `CRITICAL_PLUS`. ([#106](https://github.com/onnxruntime/onnxruntime-qnn/pull/106), [#568](https://github.com/onnxruntime/onnxruntime-qnn/pull/568))
- **Framework op tracing** — Added profiling↔trace auto-merge (onnx-op column in profiling output at detailed/optrace levels) and AOT Phase 2 sidecar discovery. ([#488](https://github.com/onnxruntime/onnxruntime-qnn/pull/488))
- **Framework op tracing** — Added `dump_qnn_ep_input_graph` session config, a source-to-optimized ONNX structural matcher, and profiling-CSV enrichment with original ONNX source ops, closing the source→optimized→QNN-op provenance gap. ([#491](https://github.com/onnxruntime/onnxruntime-qnn/pull/491))
- **QNN API error diagnostics** — `graphFinalize`, `graphExecute`, `graphCreate`, and `contextApplyBinarySection` failures now include the QNN symbolic error string, not just a bare integer code. ([#532](https://github.com/onnxruntime/onnxruntime-qnn/pull/532))
- **RMSNorm (HTP)** — Removed the dummy all-zeros beta tensor on QAIRT SDK 2.49+, which now accepts beta as a truly optional input. ([#581](https://github.com/onnxruntime/onnxruntime-qnn/pull/581))
- **4-bit block-quantized (BQ) weights on HTP** — New `enable_block_quant_weight_optimization` session option converts int4 BQ weight encodings to LPBQ when supported, falling back to the standard BQ compatibility path otherwise. See [Configuration Options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#configuration-options) for details and trade-offs. ([#307](https://github.com/onnxruntime/onnxruntime-qnn/pull/307))
- **HTP fp16 overflow clamping** — New `fp16_clamp_overflow` HTP session option (default OFF, requires QNN API >= 2.38 / QAIRT 2.49) clamps fp16 Conv overflow instead of producing NaN/Inf. Intentionally undocumented as it changes HTP numerical behavior. ([#686](https://github.com/onnxruntime/onnxruntime-qnn/pull/686))

## Op Translation Fixes

- **Pad** — Added float16 support for the `constant_value` attribute on HTP, avoiding CPU fallback. ([#546](https://github.com/onnxruntime/onnxruntime-qnn/pull/546))
- **ReduceL2 (QDQ)** — Registered in the QDQ node-unit selector so quantized `ReduceL2` fuses correctly instead of silently decomposing into an unquantized float32 island. ([#596](https://github.com/onnxruntime/onnxruntime-qnn/pull/596))
- **Clip** — Accepts `min`/`max` fed by a `DequantizeLinear` over a constant initializer (common AIMET-export pattern), by treating folded-constant DQ outputs the same as initializers. ([#586](https://github.com/onnxruntime/onnxruntime-qnn/pull/586))
- **Softmax** — Fixed HTP misbehaving when AIMET populates a non-natural output encoding (outside `[0, 1]`) to satisfy older symmetric-input MatMul requirements; now emits the correct `[0, 1]` encoding plus a `Convert` op. Recovers major accuracy loss on YoloV10/V11 detection models. ([#558](https://github.com/onnxruntime/onnxruntime-qnn/pull/558))
- **SpaceToDepth CRD fusion** — Fixed a regression where dynamic batch dimension (`-1`) in Reshape shape initializers was rejected, causing 6D-tensor CPU fallback on dynamic-batch models. ([#567](https://github.com/onnxruntime/onnxruntime-qnn/pull/567))
- **BatchNormalization** — Fixed incorrect bias-tensor reuse when two BN nodes share the same ONNX bias initializer but have different mean/variance, silently producing wrong output. Recovers major accuracy loss on Sinet. ([#582](https://github.com/onnxruntime/onnxruntime-qnn/pull/582))
- **GroupQueryAttention** — Fixed a shape mismatch where QNN's GQA op def requires `total_sequence_length` as a 0D scalar while ONNX's `com.microsoft.GroupQueryAttention` supplies it as a 1D `[1]` tensor, causing op validation failure. ([#654](https://github.com/onnxruntime/onnxruntime-qnn/pull/654))

## Bug Fixes

- **Utils** — Fixed undefined behavior from calling `std::vector::assign` with a reference into the same vector, which crashed MSVC debug builds. ([#511](https://github.com/onnxruntime/onnxruntime-qnn/pull/511))
- **Android NPU discovery** — Standalone QNN EP now detects Qualcomm devices via the `ro.soc.manufacturer` system property instead of scanning `/dev/fastrpc-cdsp*`, which Android's SELinux policy blocks for untrusted apps. Fixes `getEpDevices()` returning no NPU device (and QNN EP being unusable) on Android even on supported devices. Linux ARM64 behavior is unchanged. ([#683](https://github.com/onnxruntime/onnxruntime-qnn/pull/683))

**Full Changelog:** [rel-2.4.0...rel-2.5.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.4.0...rel-2.5.0)

## Known Issues

- **LLM model load failure (`QNN_MEMORY_ALLOCATION_ERROR`, 1002)** — Some LLM models fail to load with all EP context binaries. Workaround: enable the `enable_vtcm_backup_buffer_sharing` QNN EP option. This option is AOT-flow only and may not cover all use cases. Fix targeted for `2.6.0`.

## Contributors

This release includes contributions from:

[Ashima Jain](https://github.com/qti-ashimaj), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Nageshwar Singh](https://github.com/nagesh-qti), [Nischay Mamidi](https://github.com/qti-niscmami), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Vineeth Jatoth](https://github.com/vjatoth-qti), [Yathindra Kota](https://github.com/yath1), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo)

---

---

# ONNX Runtime QNN Execution Provider v2.4.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.26.0)<br>
**QAIRT SDK Compatibility:** 2.48.40

```
pip install onnxruntime==1.26.0
pip install onnxruntime-qnn==2.4.0
```

## Packaging

### New in 2.4.0

- **ONNX Runtime** — Compiled with v1.26.0. ([#371](https://github.com/onnxruntime/onnxruntime-qnn/pull/371))
- **ONNX opset library** — Upleveled to v1.21.0, picking up opset 26. ([#379](https://github.com/onnxruntime/onnxruntime-qnn/pull/379))
- **Artifacts** — Windows ARM64 (ARM64x), Windows x86_64, Windows ARM64EC Zip, Linux x86_64 tgz artifacts are now shipped as part of each Release.

### Platform Support

| Package | Windows ARM64 | Windows ARM64 (ARM64x) | Windows x86_64 | Linux ARM64 | Linux x86_64 | Android ARM64 |
|---|---|---|---|---|---|---|
| Python Wheel | Inference | — | AOT compilation | Inference | AOT compilation | — |
| NuGet | - | Inference | — | — | — | — |
| ZIP | Inference | Inference | AOT compilation | — | AOT compilation | — |
| tgz | — | — | — | Inference | — | — |
| Maven | — | — | — | — | — | Inference |

## New Operators and Fusions

- **GRU** — CPU (FP32) and HTP (QDQ/FP16). Time steps always unrolled. Default activations only; `layout=1` and dynamic sequence lengths not supported. ([#284](https://github.com/onnxruntime/onnxruntime-qnn/pull/284))
- **IsInf** — FP32/FP16 inputs; boolean output. ([#403](https://github.com/onnxruntime/onnxruntime-qnn/pull/403))
- **LpPool** — p ∈ {1, 2}; ranks 3/4/5. CPU FP32; HTP FP32/FP16/BF16 (V81+); GPU FP32/FP16. QDQ not supported. ([#437](https://github.com/onnxruntime/onnxruntime-qnn/pull/437))
- **OneHot** — `depth` and `values` must be constant initializers. HTP supports FP16/BF16 (V81+) and QDQ. Negative indices fall back to CPU EP. ([#466](https://github.com/onnxruntime/onnxruntime-qnn/pull/466))
- **Selu** — CPU, HTP, and GPU. FP32/FP16. ([#404](https://github.com/onnxruntime/onnxruntime-qnn/pull/404))
- **Xor** ([#402](https://github.com/onnxruntime/onnxruntime-qnn/pull/402))
- **Gather block quantize (GPU)** — Added quantization support for gather blocks in LLMs, enabling execution on Qualcomm GPU through EpContextBinary. ([#356](https://github.com/onnxruntime/onnxruntime-qnn/pull/356))
- **GroupQueryAttention (GPU)** — Support `com.Microsoft.GroupQueryAttention` by mapping onto `QNN_OP_GROUP_QUERY_ATTENTION`, enabling GQA nodes in LLMs to run on GPU for better performance. ([#424](https://github.com/onnxruntime/onnxruntime-qnn/pull/424))
- **DynamicQuantizeLinear → DequantizeLinear** — Fuses DQL+DQ round-trips into an identity Transpose, eliminating CPU fallback in models with incomplete quantization conversion. ([#490](https://github.com/onnxruntime/onnxruntime-qnn/pull/490))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- **DX12 shared memory (GPU)** — Added DX12 shared memory allocator via `enable_dx12_shared_memory_allocator` provider option, leveraging `QNN_MEM_TYPE_DX12` mem-handles. Eliminates CPU↔GPU copies of KV cache tensors for improved LLM inferencing speed. ([#213](https://github.com/onnxruntime/onnxruntime-qnn/pull/213))
- **MatMul / Gemm** — Block-quantized (`BW_FLOAT_BLOCK`) weight support on HTP. INT4/UINT4/INT8/UINT8 weights. Requires QAIRT >= 2.47. ([#476](https://github.com/onnxruntime/onnxruntime-qnn/pull/476), [#477](https://github.com/onnxruntime/onnxruntime-qnn/pull/477))
- **LayerNormalization** — Decomposes into `LN → Mul + Add` when scale/bias rank is not aligned with the normalization axes. ([#417](https://github.com/onnxruntime/onnxruntime-qnn/pull/417))
- **Resize** — Routes rank-4 linear `pytorch_half_pixel` Resize to `ResizeBilinear`. ([#393](https://github.com/onnxruntime/onnxruntime-qnn/pull/393))
- **RoiAlign** — Accepts `coordinate_transformation_mode=half_pixel` and `sampling_ratio=0`. ([#389](https://github.com/onnxruntime/onnxruntime-qnn/pull/389))
- **SimplifiedLayerNormalization** — Added to the RMSNorm QDQ node-group selector, enabling QDQ execution on HTP. ([#338](https://github.com/onnxruntime/onnxruntime-qnn/pull/338))
- **DLC validation** — `backendValidateOpConfig` now routes to the target backend (HTP/CPU/GPU) when `dump_qnn_ir_dlc=1`, instead of always using QnnIr. ([#438](https://github.com/onnxruntime/onnxruntime-qnn/pull/438))
- **Framework op tracing** — New `qnn.enable_framework_op_trace` / `qnn.framework_op_trace_dir` session options for debugging graph partitioning. ([#345](https://github.com/onnxruntime/onnxruntime-qnn/pull/345))
- **QNN CPU backend** — No longer advertised by default; set `ORT_QNN_ENABLE_CPU_BACKEND` to re-enable. ([#500](https://github.com/onnxruntime/onnxruntime-qnn/pull/500))
- **HNRD path warning** — Logs a one-shot warning when the HNRD fallback path is active. ([#453](https://github.com/onnxruntime/onnxruntime-qnn/pull/453))
- **ETW profiling** — No longer escalates via ETW when `profiling_level` is OFF. ([#446](https://github.com/onnxruntime/onnxruntime-qnn/pull/446))
- **`prepare_only` validation** — Errors at session creation if `prepare_only=1` is set without `ep.context_enable=1`. ([#514](https://github.com/onnxruntime/onnxruntime-qnn/pull/514))

## Bug Fixes

- **BatchNormalization** — Run in FP when input is u8/u16. ([#434](https://github.com/onnxruntime/onnxruntime-qnn/pull/434))
- **BatchNormalization** — Allow quantized-input / no-output-Q BN as a float island on HTP; fixes graph capture failures in NASNet-style models. ([#497](https://github.com/onnxruntime/onnxruntime-qnn/pull/497))
- **Conv + Relu** — Insert explicit Relu when fused output encoding has `zp > 0`. ([#478](https://github.com/onnxruntime/onnxruntime-qnn/pull/478))
- **GlobalAveragePool** — Remove unconditional `count_pad_for_edges = true`; aligns DLC output with the native converter. ([#460](https://github.com/onnxruntime/onnxruntime-qnn/pull/460))
- **HardSigmoid** — Fix output encodings to full [0, 1] range required by HTP. ([#473](https://github.com/onnxruntime/onnxruntime-qnn/pull/473))
- **RandomNormalLike / RandomUniformLike** — Fix "Zero tensor size!" crash caused by missing `QnnTensorWrapper` for the shape-source `x` input. ([#415](https://github.com/onnxruntime/onnxruntime-qnn/pull/415))
- **GetGenieCapability** — Fix crash from dangling `session_options_` reference on Windows ARM64 LLM model load. ([#513](https://github.com/onnxruntime/onnxruntime-qnn/pull/513))
- **Linux ARM64 NPU detection** — QNN EP now registers an NPU device on Linux ARM64 by probing `/dev/fastrpc-cdsp*`, fixing "No QNN EP devices found". ([#557](https://github.com/onnxruntime/onnxruntime-qnn/pull/557))
- **offload_graph_io_quantization** — Fix crash on EPContext load by serializing the tensor-name rename map into the EPContext node at compile time. Backward compatible with previously generated context binaries. ([#544](https://github.com/onnxruntime/onnxruntime-qnn/pull/544))
- **Quantized Gelu ↔ Erf fusion** — Support `Div`/`Mul` as the parent of `Erf` (optimizers can rewrite `Div(sqrt(2))` as `Mul(1/sqrt(2))`), canonicalize duplicated intermediate root tensor names produced by ORT, validate against outer quantized I/O when wrapped by DQ/Q, and reject fusion when intermediate QDQGroups are present to avoid accuracy loss. ([#309](https://github.com/onnxruntime/onnxruntime-qnn/pull/309))

**Full Changelog:** [rel-2.3.0...rel-2.4.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.3.0...rel-2.4.0)

## Contributors

This release includes contributions from:

[Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Cheng-Hsin Weng](https://github.com/qti-chenweng), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Mu-Chien Hsu](https://github.com/quic-muchhsu), [Nischay Mamidi](https://github.com/qti-niscmami), [Sachin Jangid](https://github.com/sachjang-qti), [Simon Janezic](https://github.com/simejanko), [Shubham Patel](https://github.com/qti-shubham),  [Tirupathi Reddy T](https://github.com/tirupath-qti), [Vineeth Jatoth](https://github.com/vjatoth-qti), [Yathindra Kota](https://github.com/yath1), [Yuduo Wu](https://github.com/qti-yuduo), [Yu-Hung Chuang](https://github.com/yuhuchua-qti)

---

---

# ONNX Runtime QNN Execution Provider v2.3.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.24.4)<br>
**QAIRT SDK Compatibility:** 2.47.0

```
pip install onnxruntime==1.24.4
pip install onnxruntime-qnn==2.3.0
```

## Packaging

### New in 2.3.0

- **NuGet** — ARM64 (ARM64X) package support added. Previously ARM64-only.
- **Linux x86_64 Python wheels** — New **preview** wheels for Ubuntu 22.04 (`manylinux_2_35_x86_64`), Python 3.11–3.14. Requires GLIBC >= 2.35 due to QAIRT library dependencies.
- **Maven (Android)** — New Android ARM64 package. Group ID / Artifact ID: `com.qualcomm.qti:onnxruntime-android-qnn`.

For instructions on building wheels across different architectures, see the [Build Guide](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/build.md).

### Platform Support

| Package | Windows ARM64 | Windows x64 | Linux ARM64 | Linux x86_64 | Android ARM64 |
|---|---|---|---|---|---|
| Python Wheel | Inference | AOT compilation | Inference | AOT compilation | — |
| NuGet | Inference | — | — | — | — |
| ZIP | Inference | — | — | — | — |
| tgz | — | — | Inference | — | — |
| Maven | — | — | — | — | Inference |

## New Operators and Fusions

- NonZero ([#217](https://github.com/onnxruntime/onnxruntime-qnn/pull/217))
- RandomNormalLike ([#266](https://github.com/onnxruntime/onnxruntime-qnn/pull/266))
- Identity ([#268](https://github.com/onnxruntime/onnxruntime-qnn/pull/268))
- **Gelu Pattern 3** — New `Erf*0.5 + 0.5` decomposition variant; fixes models previously not fused. ([#236](https://github.com/onnxruntime/onnxruntime-qnn/pull/236))
- **DynamicQuantizeLinear + MatMulInteger** — Fuses `DQL → MatMulInteger → Cast → Mul → [Add]` into a float QNN MatMul. ([#367](https://github.com/onnxruntime/onnxruntime-qnn/pull/367))
- **DynamicQuantizeLinear + ConvInteger** — Fuses `DQL → ConvInteger → Cast → Mul → [Add]` into a float QNN Conv2d. ([#364](https://github.com/onnxruntime/onnxruntime-qnn/pull/364))

For the full list of supported operators, see [Supported ONNX Operators](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators) and for supported fusions, see [Supported Operator Fusions](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-operator-fusions).

## Improvements

- Added `htp_share_resource_optimization` and `ep.enable_htp_prepare_only` provider options. See [Configuration Options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#configuration-options). ([#107](https://github.com/onnxruntime/onnxruntime-qnn/pull/107), [#347](https://github.com/onnxruntime/onnxruntime-qnn/pull/347))
- Added int32 input support for ScatterElements (QAIRT 2.45+). ([#247](https://github.com/onnxruntime/onnxruntime-qnn/pull/247))
- GatherND now uses shared index-normalization primitives for consistency with ScatterND/ScatterElements. ([#336](https://github.com/onnxruntime/onnxruntime-qnn/pull/336))
- Gemm with `beta=0.0` now maps to QNN FullyConnected without bias instead of falling back to CPU. ([#375](https://github.com/onnxruntime/onnxruntime-qnn/pull/375))
- RoiAlign now accepts `coordinate_transformation_mode=half_pixel` and `sampling_ratio=0`. ([#389](https://github.com/onnxruntime/onnxruntime-qnn/pull/389))
- MatMulNBits extended to HTP with 2-bit and 4-bit support (block sizes 32/64).([#288](https://github.com/onnxruntime/onnxruntime-qnn/pull/288))
- Graph verification in tests migrated to the public `GetEpGraphAssignmentInfo` API. ([#346](https://github.com/onnxruntime/onnxruntime-qnn/pull/346))
- Conv now supports block-quantized weights on HTP via the `BW_FLOAT_BLOCK` kernel, including int2 support. ([#429](https://github.com/onnxruntime/onnxruntime-qnn/pull/429))
- Static MSVC runtime linkage enabled for Windows x86_64 builds. ([#432](https://github.com/onnxruntime/onnxruntime-qnn/pull/432))

## Bug Fixes

- BatchNormalization: incorrect QNN offset handling for `QNN_DATATYPE_UFIXED_POINT_16` scale inputs. ([#135](https://github.com/onnxruntime/onnxruntime-qnn/pull/135))
- ThresholdedRelu: stale `add → relu → sign → mul` pattern replaced with QAIRT-aligned `Greater → Select`. ([#221](https://github.com/onnxruntime/onnxruntime-qnn/pull/221))
- Graph composition failure when `offload_graph_io_quantization=1` and a graph input fans out to multiple QDQ pairs. ([#295](https://github.com/onnxruntime/onnxruntime-qnn/pull/295))
- Softmax `axis ≠ rank-1` falling back to CPU due to missing upstream tensor wrappers at validation time. ([#304](https://github.com/onnxruntime/onnxruntime-qnn/pull/304))
- ScatterND/ScatterElements silent CPU fallback for negative or INT_64 indices. ([#311](https://github.com/onnxruntime/onnxruntime-qnn/pull/311), [#317](https://github.com/onnxruntime/onnxruntime-qnn/pull/317))
- Build failure on Ubuntu 24.04 / GCC 13 due to false-positive `-Wmaybe-uninitialized`. ([#387](https://github.com/onnxruntime/onnxruntime-qnn/pull/387))
- QNN EP failure on devices where DXCore cannot discover the NPU. ([#12](https://github.com/onnxruntime/onnxruntime-qnn/pull/12))
- ORT Core version floor raised to `>= 1.24.2`, preventing accidental downgrade. ([#448](https://github.com/onnxruntime/onnxruntime-qnn/pull/448))

**Full Changelog:** [rel/ort-qnn-ep/2.2.0...rel-2.3.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel/ort-qnn-ep/2.2.0...rel-2.3.0)

## Known Issues

- **WoS AMD64 — Python 3.11 installer issue** — `ep.get_library_path()` returns the `amd64` path instead of `arm64ec`; manually construct the path to the `arm64ec` library as a workaround. Ongoing.

## Contributors

This release includes contributions from:

[Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Jaykumar Luhar](https://github.com/qti-luharj), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Min Fong Hong](https://github.com/minfhong-qti), [Mu-Chien Hsu](https://github.com/quic-muchhsu), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Xia Han](https://github.com/xiha0704), [Yathindra Kota](https://github.com/quic-ykota), [Yu-Hung Chuang](https://github.com/yuhuchua-qti), [Yuduo Wu](https://github.com/qti-yuduo)

---

---

# ONNX Runtime QNN Execution Provider v2.2.0
This release delivers operator coverage improvements, multi-NPU device selection, and build fixes.

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.24.4)<br>
**QAIRT SDK Compatibility:** 2.46.0

```
pip install onnxruntime==1.24.4
pip install onnxruntime-qnn==2.2.0
```

## Bug Fixes

- QNN EP: Fixed `GlobalMaxPool`/`GlobalAveragePool` falsely claiming rank-3 support; unified the 3D→4D reshape path with windowed pool ops. ([#201](https://github.com/onnxruntime/onnxruntime-qnn/pull/201))
- QNN EP: Restored Genie builds against QAIRT SDKs older than 2.45.0 by keying conditional compilation off the Genie API version (`GenieDlc.h` breaking change). ([#225](https://github.com/onnxruntime/onnxruntime-qnn/pull/225))
- QNN EP: Fixed GCC 13 build failures: corrected `memory_order_acq_rel` on `std::atomic::store()` to `memory_order_release`, and suppressed a false-positive `-Wmaybe-uninitialized` in `TestInputDef`. ([#228](https://github.com/onnxruntime/onnxruntime-qnn/pull/228))
- QNN EP: Fixed HNRD Model Compatibility checks incorrectly running on x86 platforms where they don't apply. ([#319](https://github.com/onnxruntime/onnxruntime-qnn/pull/319))

## Improvements

- QNN EP: Relaxed QDQ BatchNormalization selector to accept BN nodes with 2 dequantized inputs (instead of requiring 3), matching the common pattern where `bias`/`mean`/`variance` stay as float initializers. Reduces CPU fallback and graph fragmentation. ([#209](https://github.com/onnxruntime/onnxruntime-qnn/pull/209))
- QNN EP: NPU device selection now supports HTP cores with non-zero device IDs. ([#215](https://github.com/onnxruntime/onnxruntime-qnn/pull/215))

## Known Issues

- **WoS AMD64 — Python 3.11 installer issue causes inference failure** — On Windows on Snapdragon, `ep.get_library_path()` returns the `amd64` folder path instead of `arm64ec`, causing inference to fail in the AMD64 Python 3.11 environment, due to a known issue with the installer. As a workaround, manually construct the path to the `arm64ec` library. This issue affects Python 3.11 only.

### Platform Support

| Package | Windows ARM64 | Windows x64 | Linux ARM64 |
|---|---|---|---|
| Python Wheel | Inference | AOT compilation + Inference | Inference |
| NuGet | Inference | — | — |
| ZIP | Inference | — | — |
| tgz | — | — | Inference |

**Full Changelog:** [rel-2.1.0...rel/ort-qnn-ep/2.2.0](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.1.0...rel/ort-qnn-ep/2.2.0)

## Contributors

This release includes contributions from:

[Arnav Deshpande](https://github.com/qti-arnadesh), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Cheng-Hsin Weng](https://github.com/qti-chenweng), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Jeff Kilpatrick](https://github.com/qti-jkilpatrick), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Yathindra Kota](https://github.com/quic-ykota), [Yuduo Wu](https://github.com/qti-yuduo), [Yu-Hung Chuang](https://github.com/yuhuchua-qti)

---

---



# ONNX Runtime QNN Execution Provider v2.1.1
This is a patch release of the QNN Execution Provider, containing bug fixes and packaging updates.

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.24.4)<br>
**QAIRT SDK Compatibility:** 2.45.41

```
pip install onnxruntime==1.24.4
pip install onnxruntime-qnn==2.1.1
```

## Bug Fixes

- QNN EP: Fixed a per-tensor, per-inference memory leak in `OrtTensorTypeAndShapeInfo` during `ExecuteGraph` on the ABI path. ([#326](https://github.com/onnxruntime/onnxruntime-qnn/pull/326))
- QNN EP: Fixed `TryGetMaxSpillFillSize` reading all EP contexts instead of only main contexts, which caused `QNN_CONTEXT_ERROR_INVALID_CONFIG` on multi-split weight-shared models. ([#328](https://github.com/onnxruntime/onnxruntime-qnn/pull/328))

## Improvements

- QNN EP: Switched `onnxruntime_providers_qnn.dll` to static MSVC runtime linkage, eliminating the runtime dependency on `MSVCP140.dll` and `VCRUNTIME140.dll`. ([#241](https://github.com/onnxruntime/onnxruntime-qnn/pull/241))
- QNN EP: Reduced peak memory in model compatibility validation from ~200 MB to ~50 MB by removing the context blob version from compatibility checks, avoiding the fake context binary creation and preparation library load. ([#366](https://github.com/onnxruntime/onnxruntime-qnn/pull/366))

## Packaging

- Linux ARM64 Python wheels — promoted from preview (v2.1.0) to officially supported. As with Windows, wheels are published for Python 3.11 through Python 3.14.
- Linux ARM64 `.tgz` archive — new distribution shipping the QNN EP shared library and headers for use outside of Python.

### Platform Support

| Package | Windows ARM64 | Windows x64 | Linux ARM64 |
|---|---|---|---|
| Python Wheel | Inference | AOT compilation + Inference | Inference |
| NuGet | Inference | — | — |
| ZIP | Inference | — | — |
| tgz | — | — | Inference |

**Full Changelog:** [rel-2.1.0...rel-2.1.1](https://github.com/onnxruntime/onnxruntime-qnn/compare/rel-2.1.0...rel-2.1.1)

## Contributors

This release includes contributions from:

[Arnav Deshpande](https://github.com/qti-arnadesh), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Cheng-Hsin Weng](https://github.com/qti-chenweng), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Jeff Kilpatrick](https://github.com/qti-jkilpatrick), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Samrat Dutta](https://github.com/samrdutt-design), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Yathindra Kota](https://github.com/quic-ykota), [Yuduo Wu](https://github.com/qti-yuduo), [Yu-Hung Chuang](https://github.com/yuhuchua-qti)

---

---



# ONNX Runtime QNN Execution Provider v2.1.0

**ONNX Runtime Compatibility:** >= 1.24.1 (compiled with v1.24.4)
**QAIRT SDK Compatibility:** 2.45.40

```
pip install onnxruntime
pip install onnxruntime-qnn==2.1.0
```

---

## Highlights

QNN EP 2.1.0 adds Genie backend support for on-device LLM inference, 64-bit uDMA (user-DMA) for next-gen hardware, seven new operators, four graph-level fusions, and significant memory and startup performance improvements for large model deployments on ARM64 Windows.

---

## New Features

### Genie Backend Support
Added Genie backend integration for ONNX Runtime, enabling on-device LLM inference through the Qualcomm Genie runtime. Genie operates on pre-compiled context binaries and provides optimized execution for generative AI workloads.

### 64-bit Extended uDMA (user-DMA) Mode
Enabled 64-bit Extended uDMA (user-DMA) for v81+ hardware via the `extended_udma` provider option. Allows far-mapping of weights and spill/fill buffers, expanding addressable memory for large models on next-generation Qualcomm devices.

### File-Mapped Weights on ARM64 Windows
Enabled Windows file mapping of weights and context binaries on ARM64. Multiple ORT sessions can share a single loaded context binary, eliminating per-session heap allocation. Significantly improves memory efficiency and initialization time for LLM-scale deployments. Automatically disabled when `context_embed_mode=1`.

### HTP Weight Sharing on ARM64
Enabled HTP weight sharing on ARM64. A warning is logged on unsupported platforms.

### Parallelized Graph Prepare
Introduced `QnnJobThreadPool` to parallelize graph finalization during `ComposeGraph`. Reduces ORT session creation time for models with many subgraphs.

### Runtime Version Query
Added `__version__` attribute to the QNN EP Python package:
```python
import onnxruntime_qnn as qnn_ep
print(qnn_ep.__version__)
```

### GetHardwareDeviceIncompatibilityDetails API
Implemented the `GetHardwareDeviceIncompatibilityDetails` API for the QNN ABI EP, enabling callers to retrieve structured details about hardware incompatibilities at runtime.

### Offline x64 Compilation with MEMHANDLE IO Type
Extended offline compilation support to x64 platforms for graphs using MEMHANDLE IO type (previously ARM64-only).

---

## New Operator Support (7 new ops)

| Operator | Backends | Notes |
|---|---|---|
| **Softplus** | CPU, HTP | U8/U16 quantized on HTP; ranks > 4 on CPU only |
| **RotaryEmbedding** | HTP | QNN_OP_ROPE via new RopeOpBuilder |
| **Tan** | CPU, HTP | Standard trigonometric op |
| **IsNaN** | CPU, HTP | Boolean output |
| **GroupNormalization** | HTP | Group normalization |
| **SimplifiedLayerNormalization** | HTP | RMSNorm-style normalization |
| **RoiAlign** | HTP | Region of interest alignment |

### Improved Operators

- **SpaceToDepth** — Added DCR (Depth-Column-Row) mode attribute.
- **Resize** — Added cubic interpolation mode.

For a complete list of operators supported by QNN and ORT QNN EP, refer to the [ORT QNN EP operator list](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators). For detailed QNN operator definitions and backend-specific constraints, see the [QNN Master Operator Definition](https://docs.qualcomm.com/doc/80-63442-10/topic/MasterOpDef.html).

---

## Graph Optimizations & Fusions

### Reshape-Transpose-Reshape → SpaceToDepth Fusion
Folds Reshape-Transpose-Reshape sequences (including surrounding pre/post transpose ops) into a single SpaceToDepth op. Resolves context binary failures caused by 6D transpose/reshape graphs and brings parity with QAIRT converter behavior.

### LayerNorm Decomposed Pattern Fusion
Detects decomposed LayerNorm subgraphs in ONNX models and fuses them into a single `QNN_OP_LAYER_NORM` operator.

### Gemm Decomposition for Dynamic Bias
Extended Gemm handling for cases where the bias tensor is an intermediate (NATIVE) tensor. Decomposes Gemm into FC + ElementWiseAdd, fixing compatibility with models where ORT's MatMulAddFusion produces Gemm ops with dynamic bias (e.g., CLIP-style text projection layers).

### 6D Reshape-Einsum-Reshape Pattern
Added handling for 6D Reshape-Einsum-Reshape patterns that previously caused compilation failures.

---

## Bug Fixes

Various correctness and stability fixes across the EP.

---

## Infrastructure & Packaging

- **Unified x64 + ARM64EC wheel** — Single Python wheel supports both Windows x64 and Windows ARM64 targets

---

### Platform Support

| Package | Windows ARM64 | Windows x64 |
|---|---|---|
| Python Wheel | Inference | AOT compilation + Inference |
| NuGet | Inference | — |
| ZIP | Inference | — |

---

## Known Issues

- **SpaceToDepth FP32 accuracy** — FP32 validation tests for the SpaceToDepth operator have been disabled due to known accuracy issues. A fix is targeted for the next release.

---

## Contributors

This release includes contributions from:

[Arnav Deshpande](https://github.com/qti-arnadesh), [Ashwath Shankarnarayan](https://github.com/qti-ashwshan), [Badri Narayanan](https://github.com/qti-mbadnara), [Calvin Nguyen](https://github.com/quic-calvnguy), [Cheng-Hsin Weng](https://github.com/qti-chenweng), [Chun-Chih Teng](https://github.com/qti-chuteng), [Hua-Yu Chou](https://github.com/huaychou), [Hung-Jui Wang](https://github.com/qti-hungjuiw), [Jeff Kilpatrick](https://github.com/qti-jkilpatrick), [Kuan-Yu Lin](https://github.com/kuanyul-qti), [Kyle Romero](https://github.com/qti-kromero), [Matthew Sinclair](https://github.com/qti-mattsinc), [Mike Hsu](https://github.com/quic-muchhsu), [Min Fong Hong](https://github.com/minfhong-qti), [Samrat Dutta](https://github.com/samrdutt-design), [Shubham Patel](https://github.com/qti-shubham), [Tirupathi Reddy T](https://github.com/tirupath-qti), [Yathindra Kota](https://github.com/quic-ykota), [Yuduo Wu](https://github.com/qti-yuduo), [Yu-Hung Chuang](https://github.com/yuhuchua-qti)

---
---

# ONNX Runtime QNN Execution Provider v2.0.0 (Preview)

**v2.0.0 is the first Plugin QNN EP (Preview) release** — a standalone package that brings Qualcomm hardware acceleration to any standard ONNX Runtime installation, with no custom ORT build required.

```
pip install onnxruntime
pip install onnxruntime-qnn==2.0.0
```

---

## What is the Plugin QNN EP?

Starting with v2.0.0, the QNN Execution Provider ships as a **standalone shared library** (`onnxruntime_providers_qnn.dll`) built on the [Execution Provider ABI](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/) introduced in ONNX Runtime 1.24.1. The plugin is registered at runtime and only links against the standard ONNX Runtime shared library — no internal ORT dependencies, no custom builds.

This replaces the previous built-in EP model (distributed as `onnxruntime-qnn` without a version pin) with a decoupled plugin that can be versioned and released independently.

---

## Highlights

### Feature Parity with ORT 1.24 Built-in QNN EP

v2.0.0 delivers the same capabilities as the built-in QNN EP in ONNX Runtime 1.24, re-implemented on the new plugin architecture:

- **97 ONNX operators supported** — [full operator list](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#supported-onnx-operators)
- **HTP, CPU, and GPU backend support** via [Qualcomm AI Runtime SDK (QAIRT)](https://qpm.qualcomm.com/#/main/tools/details/Qualcomm_AI_Runtime_SDK)
- **Context binary caching** with cross-version compatibility verification
- **Mixed precision inference** — automatic FP32-to-FP16 conversion on HTP
- **QDQ quantization** — per-tensor, per-channel, and low power block quantization
- **Graph optimizations** — operator fusions (Gelu, LPBQ MatMul/Gemm, HardSigmoid, channel shuffle, and more)
- **Weight sharing** across inference sessions
- **HTP performance tuning** — burst/balanced/power-saver modes, RPC latency control
- **Profiling support** — ETW, QNN profiling, and Perfetto trace integration

As a standalone plugin, the QNN EP is no longer tied to ONNX Runtime core release timelines. This enables faster iteration on Qualcomm-specific features and optimizations.

---

## Migration

Migrating from the built-in QNN EP (`onnxruntime-qnn`) to the Plugin QNN EP (`onnxruntime-qnn==2.0.0`) requires changes to both installation and session setup.

| | Built-in QNN EP | Plugin QNN EP (v2.0.0) |
|---|---|---|
| Install | `pip install onnxruntime-qnn` | `pip install onnxruntime` + `pip install onnxruntime-qnn==2.0.0` |
| ORT build | Custom build with QNN | Standard ORT release |
| EP registration | Automatic | Explicit plugin registration via `register_execution_provider_library` |

**Client impact and migration guide:**
- [Plugin EP Usage Guide](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html) — covers the new registration API and session setup
- [C++ example](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#c)
- [Python example and more](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#qnn-execution-provider)

---

## Dependencies

| Component | Version | Notes |
|---|---|---|
| **QAIRT SDK** | 2.42.0 | Other QAIRT SDK versions may also be used |
| **ONNX Runtime** | 1.24.1+ | Compatible with any ORT version supporting the EP ABI |
| **OGA** | 0.13 | [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) |

### Platform Support

| Package | Windows ARM64 | Windows x64 |
|---|---|---|
| Python Wheel | Inference | AOT compilation |
| NuGet | Inference | — |
| ZIP | Inference | — |

---

## Resources

| Topic | Link |
|---|---|
| QNN EP documentation | [QNN-ExecutionProvider.md](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md) |
| Build from source | [Build Guide](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/build.md) |
| Development guide | [Development Guide](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/development.md) |
| Plugin EP overview | [Plugin EP Libraries](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/) |
| Plugin EP usage | [Plugin EP Usage](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html) |

---

## Contributors

This release includes contributions from the Qualcomm engineering teams.
