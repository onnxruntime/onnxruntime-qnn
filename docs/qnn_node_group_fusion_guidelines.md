# QNN EP Node-Group Fusion — Developer Guidelines

A checklist for implementing a new **node-group fusion** that represents a multi-op ONNX subgraph as one or more QNN ops. These live in `onnxruntime/core/providers/qnn/builder/qnn_node_group/`. (For ordinary NodeUnit translation, see [qnn_op_builder_guidelines.md](qnn_op_builder_guidelines.md) — that's a different mechanism.)

All file paths are relative to the repo root.

## 0. Decide Whether You Need a Fusion (do this first)

- Route at the **OrtNodeUnit** level: one unit may already contain a `DQ* -> target -> Q*` group. Raw ONNX node count alone does not distinguish an op builder from a fusion.
- For ordinary translation of one NodeUnit, start with an **op builder**. Use a fusion when matching/claiming spans NodeUnits or needs specialized group handling. The group may emit one QNN op or a tensor-only decomposition; the number of emitted ops need not be smaller.
- Before writing new code, check the existing inventory (§7) — your pattern may already be covered or share a starting op with an existing fusion.

## 1. The `IQnnNodeGroup` Interface / Base Contract

Defined in [qnn_node_group.h](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.h). Subclass `IQnnNodeGroup` and implement five pure-virtual methods:

| Method | Contract |
|---|---|
| `Ort::Status IsSupported(QnnModelWrapper&, const Ort::Logger&) const` | Return OK iff every operation in the lowering can be emitted on this backend. Called during `GetCapability`. |
| `Ort::Status AddToModelBuilder(QnnModelWrapper&, const Ort::Logger&) const` | Emit the fused QNN op(s). Called during `Compile`. |
| `gsl::span<const OrtNodeUnit* const> GetNodeUnits() const` | All NodeUnits this group claims. Order is **not** required to be topological — it's used only to register claimed NodeUnits and enumerate nodes for partitioning. Any `node_units_[0]`/`.back()` dependence is the fusion's own private convention. |
| `const OrtNodeUnit* GetTargetNodeUnit() const` | The topological anchor — the convergence point of all input paths. Drives the group's slot in the emission sort (§2). |
| `std::string_view Type() const` | Human-readable type string. **Load-bearing:** used as a JSON key in the framework op trace (`fusion_count`) — renaming is a breaking change. |

- The interface does **not** declare `TryFusion` — that is a *static* factory on each subclass, referenced only by the registry (§2).
- A single concrete NodeUnit is wrapped as an `IQnnNodeGroup` via the built-in `QnnNodeUnitWrapper` in [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc) — it is the only group type that delegates to op-builders.

### Lifecycle (matching runs in both `GetCapability` and `Compile`)

`GetQnnNodeGroups` is the single entry point, called from:
1. **`GetCapability` / partitioning** ([qnn_execution_provider.cc](../onnxruntime/core/providers/qnn/qnn_execution_provider.cc)) — builds all groups, calls `IsSupported`; if OK, every node in every claimed NodeUnit is added to `supported_nodes`.
2. **`Compile` / graph composition** ([qnn_model.cc](../onnxruntime/core/providers/qnn/builder/qnn_model.cc)) — **rebuilds a fresh set of groups** against a different `QnnModelWrapper`, then calls `AddToModelBuilder` in topological order.

**Consequences a developer MUST know:**
- `TryFusion` runs in both phases; `IsSupported`/`AddToModelBuilder` must stay consistent with what it matched. This is why the standard pattern funnels both through one shared `CreateOrValidateOnQnn` helper (§5).
- The outer Compile loop calls `AddToModelBuilder`, but rebuilding groups also re-runs factory support checks. Keep them valid in both phases; see [onnxruntime/core/providers/qnn/builder/qnn_model.cc:QnnModel::ComposeGraph](../onnxruntime/core/providers/qnn/builder/qnn_model.cc).
- The Phase-1 group object is discarded after `GetCapability`; Phase 2 builds entirely distinct objects against a different graph/`QnnModelWrapper`. **Never cache `OrtNode*` / `OrtNodeUnit*` across the two passes.**

## 2. Discovery / Registration

The registry is a static map from **starting op type** → an ordered list of fusion factory functions in [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc):

```cpp
static std::unordered_map<std::string, std::vector<FusionFunc>> fusions = {
    {kOpDequantizeLinear, {DQQFusion::TryFusion}},
    {kOpGemm, {LowPowerBlockQuantizedGemmFusion::TryFusion, ReshapeGemmFusionGroup::TryFusion4,
              ReshapeGemmFusionGroup::TryFusion3, ReshapeGemmFusionGroup::TryFusion2}},
    {kOpTranspose, {ChannelShuffleFusion::TryFusion, TransposeReshapeTransposeFusion::TryFusion}}};
```

**To register a new fusion:**
- Add the `#include` near the top of [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc).
- Add an entry `{kOpStartOp, {MyFusion::TryFusion}}` (or insert into an existing op's vector), using the centralized constants in [qnn_op_types.h](../onnxruntime/core/providers/qnn/builder/qnn_op_types.h).

**Ordering / priority** — `TryQnnFusions()` tries each factory **in vector order and returns the first non-null result**. For shared starting ops, **the more specific fusion must come first** (e.g. `TryFusion4` before `TryFusion3` before `TryFusion2`).

**Starting-NodeUnit gate** — `TryQnnFusions()` only fires for `SingleNode`-type NodeUnits, with a hardcoded exception list (`Gather`/`MatMul`/`Gemm`/`Erf`/`Tanh`/`Reshape`/`Concat`) for ops that may start from a QDQ group. **If your starting op can appear as a QDQ group, you must add it to this list** or your `TryFusion` is never called.

**Double-claim prevention is two-layered:**
1. The dispatcher skips a starting NodeUnit already in `node_unit_to_qnn_node_group` *before* trying any fusion.
2. The traversal helpers (§3) refuse any *neighbor* already in that map.

After a successful fusion, **every** member NodeUnit is inserted into the map. Note the first loop visits each NodeUnit only at the NodeUnit's own representative node — distinct from the group's `GetTargetNodeUnit()`, which is used in the *second* loop to decide sort order. Leftover NodeUnits become `QnnNodeUnitWrapper` single-op groups.

**Op packages (UDOs)** — op packages are not in the shared map. Each session builds `ModelSettings::udo_packages` (op type -> package names) from its `op_packages` option, and `TryQnnFusions()` first calls `TryUdoFusions()` in [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc). For a standalone node with a route, it tries each package through `UDOQDQFusion::TryFusion`; if none accepts, dispatch continues with the native fusions above.

## 3. The `TryFusion` / Pattern-Matching Convention

`FusionFunc` is the registry's function type (see [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc)). Every `TryFusion` must match it exactly:

```cpp
std::unique_ptr<IQnnNodeGroup> TryFusion(
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& starting_node_unit,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
    const Ort::Logger& logger);
```

- `node_to_node_unit` — keyed on `OrtNode*`; resolves any node reached by graph traversal to its owning NodeUnit.
- `node_unit_to_qnn_node_group` — keyed on `OrtNodeUnit*`; the set of **already-claimed** NodeUnits (value = the claiming group). A NodeUnit absent from this map is still available. Thread it into every helper call.

Canonical structure:

1. **Guard the trigger op first** — the map key is the only enforcement (e.g. [dq_q_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/dq_q_fusion.cc) re-checks op type + `SingleNode`).
2. **Walk the graph via the appropriate shared helpers**; sequence edges require the dedicated consumer helper below.
3. **Verify structural / constant constraints**; return `nullptr` on any mismatch.
4. **Validate on QNN** before committing (§5).
5. **Construct and return** the `unique_ptr<IQnnNodeGroup>`.

### `SingleNode` vs `QDQGroup` and how fusions see quant params

A `NodeUnit` is either `SingleNode` (one node) or `QDQGroup` (`DQ*→target→Q*`). `GetNode()` returns the target op in both cases; the wrapping quantizers are reached via `GetDQNodes()` / `GetQNodes()` (as `GetChildNodeUnitAllowQdq()` does in [utils.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.cc)). Because most helpers reject `QDQGroup` neighbors, fusions normally operate on standalone float nodes; only the gate-listed starting ops (§2) may anchor a fusion from a `QDQGroup`.

### Traversal helpers ([utils.h](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.h) / [utils.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.cc))

Every helper takes both maps and refuses a neighbor already in `qnn_node_group_map` (the front-line double-claim guard) and a neighbor that produces a graph output. **Beyond that, the guarantees differ — do not assume uniform checks:**

- **Single fan-out** (parent has exactly one consumer) is enforced **only by child helpers** (`GetOnlyChildOfType`, `GetOnlyChildOfOutput`, `GetChildNodeUnitAllowQdq`). The **parent walkers do NOT** check it ([utils.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.cc)).
- **`SingleNode` enforcement**: only `GetOnlyChildOfType`, `GetParentOfType`, `GetParentOfInputByName`. `GetParentOfInput` and `GetOnlyChildOfOutput` may return a `QDQGroup`; `GetChildNodeUnitAllowQdq` deliberately allows QDQ.
- **Op-type matching**: done by `GetOnlyChildOfType` / `GetParentOfType` (against a list). `GetParentOfInput` / `GetOnlyChildOfOutput` match on a specific IODef name only — **you must check the returned NodeUnit's `OpType()` yourself.**

| Helper | Use |
|---|---|
| `GetOnlyChildOfType` | Strict downstream walk; child must be the parent's only consumer and a `SingleNode`. |
| `GetChildNodeUnitAllowQdq` | Like above but skips through the NodeUnits' own Q/DQ wrappers to the next math op; a standalone Q/DQ (e.g., a requantization) in between returns `nullptr`. |
| `GetParentOfType` / `GetParentOfInput` / `GetParentOfInputByName` | Upstream walks (no single-consumer check). |
| `GetOnlyChildOfOutput` | Downstream walk keyed on a specific output IODef (no `SingleNode` check). |
| `GetReduceAxes`, `GetInitializerDataAsInt64` | Read constant attrs/initializers. |

For sequence edges, use [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc:FindUniqueSequenceConsumer](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc). It counts all raw-node consumers before filtering by op type or NodeUnit kind, so an unexpected or QDQ-wrapped consumer cannot disappear from the fan-out check. Separately reject an exposed sequence graph output and check each claimed NodeUnit against the ownership map.

The same sequence utility contains [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc:RegisterSequenceInputs](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc) for preserving existing element wrappers and [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc:GetSequenceOutputTensorType](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc) for APP_READ/NATIVE output-role selection.

### Representative examples (copy these)

- **Trivial 2-node — `DQQFusion`** ([dq_q_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/dq_q_fusion.cc)): guard DQ → `GetOnlyChildOfType({QUANTIZE_LINEAR})` → verify scale/zp via `IsDQQConversion` → `ValidateOnQnn` → construct.
- **Fixed-shape chain — `ChannelShuffleFusion`** ([channel_shuffle_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/channel_shuffle_fusion.cc)): chains `GetOnlyChildOfType` five times (`Transpose→Reshape→Transpose→Reshape→Transpose`), then heavy numeric validation including a canceling-perm-pair check.
- **Multi-variant + QDQ-aware — `GeluFusion`** ([gelu_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/gelu_fusion.cc)): walks up/down to discriminate three GELU variants; canonicalizes QDQ-duplicated tensor names; rejects mixed standalone-Q/DQ topology; keeps **separate validation vs. creation IODefs**.

## 4. Emitting QNN Nodes in `AddToModelBuilder`

**Fusions build QNN nodes directly on the `QnnModelWrapper` — they do NOT delegate back to op-builders** (`GetOpBuilder` is called only by `QnnNodeUnitWrapper`). Emission idiom (from [dq_q_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/dq_q_fusion.cc)):

```cpp
QnnTensorWrapper input_tensor, output_tensor;
RETURN_IF_ERROR(qmw.MakeTensorWrapper(input_def, input_tensor));
RETURN_IF_ERROR(qmw.MakeTensorWrapper(output_def, output_tensor));
RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(input_tensor)), "...");
RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(output_tensor)), "...");
RETURN_IF_NOT(qmw.CreateQnnNode(node_name, QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_CONVERT,
                                {input_def.name}, {output_def.name}, /*params*/{}, validate), "...");
```

Supporting machinery:
- **Tensors** from `OrtNodeUnitIODef` via `qmw.MakeTensorWrapper` + `qmw.AddTensorWrapper`. Guard re-adds with `IsQnnTensorWrapperExist` when a tensor may already exist ([gelu_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/gelu_fusion.cc)).
- **Params** via `QnnParamWrapper` (scalar) or tensor params + `qmw.AddParamWrapper`, collecting `param_tensor_names` for `CreateQnnNode` (see ChannelShuffle axis/num_groups in [channel_shuffle_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/channel_shuffle_fusion.cc)).
- **Node naming**: `utils::UniqueNameGenerator().New(node_unit)`. This generator is **stateful/global** (a process-wide counter, see `UniqueNameGenerator` in [qnn_utils.h](../onnxruntime/core/providers/qnn/builder/qnn_utils.h)). Safe for one-shot node names; but if a *decomposing* fusion mints intermediate **tensor** names that must be referenced later, see the cross-pass footgun in [qnn_op_builder_guidelines.md](qnn_op_builder_guidelines.md) §12.5 — use a deterministic rename, not the global generator, for names that must be stable across the two passes.
- **Group boundaries**: identify every external input and required output from the matched pattern; first/last NodeUnit positions are only class-specific conventions. Set the target to the convergence point of all dependencies, as in [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc:SequenceAtFusion::GetTargetNodeUnit](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc).
- **Helper operations** must meet the backend's constraints too. SequenceAt skips Concat when `N == 1`; its Gather output is `NATIVE`, and only the final Reshape output is `APP_READ` when exposed by the graph. See [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc:CreateOrValidateOnQnn](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc).

## 5. Validation Pattern (`IsSupported` Dry-Run)

Prefer one construction body shared by support checking (`validate=true`) and emission (`validate=false`). Macros are optional. Pass the same flag to **every** emitted operation and helper, including each input/output Reshape, Concat, Cast, and arithmetic node:

```cpp
RETURN_IF_NOT(qmw.CreateQnnNode(node_name, QNN_OP_PACKAGE_NAME_QTI_AISW, op_type,
                                std::move(input_names), std::move(output_names),
                                std::move(param_names), validate), "...");
```

This is supported for fusions: [onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc:QnnModelWrapper::CreateQnnNode](../onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc) validates without appending an operation when the flag is true. Use [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc:CreateOrValidateOnQnn](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.cc) and [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_length_fusion.cc:CreateOrValidateOnQnn](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_length_fusion.cc) as multi-operation examples. SequenceLength validates every reduction and accumulation plus the Reshape, zero multiply, Cast to INT32 and INT32 Add; exposed outputs also validate the final INT32-to-INT64 Cast. N=1 omits accumulation, and real input roles, static values and final output roles are preserved in both paths.

- Validate actual input count, dimensions, dtype, quantization parameters, scalar/tensor parameters, and tensor roles (`STATIC`, `APP_WRITE`, `NATIVE`, `APP_READ`). A supported dtype alone does not establish rank, arity, or layout support.
- Check effective datatypes and static buffer sizes after [onnxruntime/core/providers/qnn/builder/qnn_def.h:QnnTensorWrapper::QnnTensorWrapper](../onnxruntime/core/providers/qnn/builder/qnn_def.h) conversion: requested INT64 NATIVE tensors and populated INT64 STATIC tensors become INT32, while an INT64 APP_READ output stays INT64. SequenceLength uses INT32 arithmetic and validates an additional INT32-to-INT64 Cast for exposed outputs; constructor arguments alone do not prove matching Add datatypes.
- Direct calls to [onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc:QnnModelWrapper::ValidateQnnNode](../onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc) remain valid when their configurations match emission, including every helper operation. A separate simplified probe can silently drift from construction.
- The factory must validate before returning a group and return `nullptr` on rejection. Its support helper returns a non-OK `Ort::Status`; preserve graceful fallback instead of claiming a pattern that will fail during compilation.
- [onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc:TryQnnFusions](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc) owns a `FusionValidationGuard` for each candidate and commits after acceptance and affinity checks. **Do not nest another guard inside a fusion.** Rejection removes newly registered tensors/params; it does not restore mutations to preexisting wrappers. See [onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc:QnnModelWrapper::FusionValidationGuard](../onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.cc).
- Existing backend workarounds, such as ChannelShuffle's skipped validation API call, are exceptions to investigate, not a reason to omit helper-op validation in new fusions.

### SequenceAt position checks

SequenceAt currently supports constant scalar INT32/INT64 positions in the fused path. Check the original value in INT64 against `[-N, N-1]`, normalize valid negatives, then narrow; also prove the sequence length fits the target index type. See [onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc:GetNormalizedPosition](../onnxruntime/core/providers/qnn/builder/qnn_node_group/sequence_utils.cc).

Initializer presence is insufficient: [onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.h:QnnModelWrapper::IsConstantInput](../onnxruntime/core/providers/qnn/builder/qnn_model_wrapper.h) queries ORT's constant-initializer predicate, excluding overridable defaults. Cast and negative-index normalization do not prove bounds. Without a runtime guard, this fusion declines dynamic/computed positions for CPU checking; it must not clamp them or assume Gather rejects every invalid index. This restriction is specific to SequenceAt, not a blanket policy for other index operators. Document fallback requirements when changing supported cases.

### Backend awareness (HTP / CPU / GPU)

`IsSupported`/`TryFusion` receive no backend enum directly, but `QnnModelWrapper::GetQnnBackendType()` exposes it and fusions routinely gate on it:
- LPBQ MatMul/Gemm require NPU (`IsNpuBackend(...)`, [lpbqmatmul_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/lpbqmatmul_fusion.cc), [lpbqgemm_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/lpbqgemm_fusion.cc));
- `ReshapeGemmFusionGroup` bails on GPU ([reshape_gemm_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/reshape_gemm_fusion.cc));
- `SpaceToDepthFusion` branches on backend ([spacetodepth_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/spacetodepth_fusion.cc)).

If your fused QNN op is only available on some backends, gate in **`TryFusion`** (so the pattern falls back cleanly to single-op groups) rather than only in `IsSupported`.

### What happens if `AddToModelBuilder` fails in Phase 2

If `AddToModelBuilder` returns non-OK during Compile, the error is logged at ERROR and returned immediately, **aborting the entire graph composition** — there is no fallback at this stage ([qnn_model.cc](../onnxruntime/core/providers/qnn/builder/qnn_model.cc)). This is exactly why `TryFusion` must run `ValidateOnQnn` before claiming: anything that passes Phase-1 `IsSupported` but fails here kills the whole partition's Compile.

### Regression checks for decompositions

- **Validation contract:** inject rejection at each distinct helper stage, including a later repeated operation. Check actual descriptors, rejection propagation, rollback of new tensors/params, preservation of existing registrations, and zero backend tensor creation/node addition during validation. Direct factory tests must supply the guard normally owned by the dispatcher. See [onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc:ValidatesCompleteLoweringAndRollsBackRejection](../onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc).
- **Validation/emission parity:** compare captured operation descriptors for both paths, including static data, reduction axes and BOOL8 `keep_dims`. Cover single-element and repeated-operation graphs, FP16, and internal versus graph outputs. See [onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc:ValidatesEmittedGraphAndRollsBackRejection](../onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc).
- **Composition fixture lifecycle:** a backend callback stub is insufficient if the emitter has no graph. Create a nonnull stub graph through the wrapper, and keep the emitter alive until after wrapper destruction; see [onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc:QnnUnit_SequenceAtFusionValidationTest::InitializeFusionModel](../onnxruntime/test/providers/qnn/component/qnn_node_group_test.cc).
- **Placement and runtime behavior:** retain upstream-producer coverage for the convergence target. For SequenceAt, cover INT32/INT64 boundaries, extremes and narrowing-wrap values, computed positions, and overridable initializers. Keep valid static cases on QNN. For fallback cases, verify CPU placement, successful session creation, and invalid-index errors from `Run`; a reference run or initialization failure does not prove this contract. See [onnxruntime/test/providers/qnn/qnn_node_group/sequence_at_fusion_test.cc:CheckSequenceAtPositions](../onnxruntime/test/providers/qnn/qnn_node_group/sequence_at_fusion_test.cc).
- **Sequence boundaries:** cover exposed sequence outputs, mixed consumers, symbolic/unknown dimensions or rank in both the first and later elements, and a genuine sequence-valued graph input. Exercise relevant rejection paths with HTP options too. A `SequenceEmpty` node is not a sequence graph input. See [onnxruntime/test/providers/qnn/qnn_node_group/sequence_length_fusion_test.cc:CheckSequenceLengthRejection](../onnxruntime/test/providers/qnn/qnn_node_group/sequence_length_fusion_test.cc).
- **Results and structure:** for SequenceLength, assert returned scalar INT64 type, shape `{}`, element count and value separately from QNN's `{1}` representation. Check every reduction's axes/`keep_dims`, intermediate shapes and op counts so missing operations cannot pass vacuously. See [onnxruntime/test/providers/qnn/qnn_node_group/sequence_test_utils.h:AssertSequenceLengthValue](../onnxruntime/test/providers/qnn/qnn_node_group/sequence_test_utils.h) and [onnxruntime/test/providers/qnn/qnn_node_group/sequence_length_fusion_test.cc:CheckSequenceLengthGraph](../onnxruntime/test/providers/qnn/qnn_node_group/sequence_length_fusion_test.cc). Finite-data coverage does not establish NaN/Inf correctness.
- **Executed coverage:** select the build variant that defines `QNN_EP_INTERNAL_SYMBOL_ACCESS`; otherwise component test bodies are omitted ([onnxruntime_unittests.cmake](../cmake/onnxruntime_unittests.cmake)). Confirm nonzero matching tests and report backend skips separately from passes. Test code and an empty filtered run are not execution evidence.

## 6. Naming, File Layout, CMake

- **One `.h` + `.cc` per fusion** in `builder/qnn_node_group/`, snake_case named after the pattern (`gelu_fusion`, `channel_shuffle_fusion`). Shared helpers live in `utils.{h,cc}` and `dq_integer_op_fusion_utils.{h,cc}`.
- **Copyright header**: Microsoft for MS-authored files; Qualcomm files carry `// Copyright (c) Qualcomm Technologies, Inc.... SPDX-License-Identifier: MIT`. Preserve the existing one when editing.
- **Class conventions**: `ORT_DISALLOW_COPY_AND_ASSIGNMENT(Name);` in the public section; a doc-comment ASCII diagram of the matched pattern above the class (every header has one); `Type()` returning a literal or `static constexpr std::string_view kType`; pattern helpers in an anonymous namespace in the `.cc`.
- **CMake: nothing to do.** [onnxruntime_providers_qnn.cmake](../cmake/onnxruntime_providers_qnn.cmake) uses `GLOB_RECURSE ... CONFIGURE_DEPENDS "*.h" "*.cc"`; new files are picked up on the next configure.

## 7. Existing Fusions (precedent inventory)

| Starting op | Fusion | Pattern → QNN result |
|---|---|---|
| `DequantizeLinear` | `DQQFusion` | Lone `DQ→Q` (equal scale type, differing zp) → QNN Convert |
| `DynamicQuantizeLinear` | `DqlDqFusion` | `DQL→DQ` fake-quant round-trip → identity Transpose |
| `MatMulInteger` | `DQMatMulIntegerFusion` | `DQL→MatMulInteger→Cast→Mul→Mul→[Add]` → float QNN MatMul |
| `ConvInteger` | `DQConvIntegerFusion` | `DQL→ConvInteger→Cast→Mul→Mul→[Add]` → float QNN Conv2d |
| `Gather` | `GatherTransposeReshapeFusion` | `Gather(axis=4)→Transpose→Reshape` rank-6→rank-4 → QNN Gather |
| `HardSigmoid` | `HardSigmoidMulFusion` | `x * HardSigmoid(x)` → QNN HardSwish |
| `MatMul` | `LowPowerBlockQuantizedMatMulFusion` | `DQ→Q→MatMul(+DQ,DQ,Q)` LPBQ → QNN MatMul w/ LPBQ |
| `Gemm` | `LowPowerBlockQuantizedGemmFusion`, then `ReshapeGemmFusionGroup::TryFusion4/3/2` | LPBQ FC; `[Reshape→]Gemm[→Reshape]` → QNN FullyConnected |
| `Mul` | `ScaleSoftmaxFusion` | `Softmax(Mul(x, scale))` (single-element scale) → QNN Softmax(beta=scale) |
| `Cast` | `CastLoneQFusion` | Orphaned `Cast→Q` |
| `Erf` | `GeluFusion` | 3 GELU ONNX expansions/variants → QNN Gelu |
| `ReduceMean` | `LayerNormFusion` | Full LayerNorm expansion → QNN LayerNorm |
| `Einsum` | `ReshapeEinsumReshapeNodeGroup` | `Reshape→Einsum→Reshape` (6D) → Reshape+DepthToSpace+Transpose |
| `Reshape` | `SpaceToDepthFusion`, then `Rank6ToRank5Fusion` | SpaceToDepth lowering; rank-6 `Reshape→Transpose→Reshape` → rank-5 |
| `Concat` | `SliceConcatSpaceToDepthFusion` | Strided `Slice` tiling (4 tiles) + `Concat(axis=1)` → `PreT + SpaceToDepth(DCR; two unequal-block stages for Focus order) + PostT + [Gather]` |
| `Transpose` | `ChannelShuffleFusion`, then `TransposeReshapeTransposeFusion` | ChannelShuffle (5-node); `Transpose→Reshape→Transpose` → Reshape |
| `SequenceConstruct` | `SequenceAtFusion`, `SequenceLengthFusion` | Tensor-only sequence access/length decompositions; inspect each matcher's constant, shape, dtype and fan-out constraints |
| *(per session)* | `UDOQDQFusion` | `[DQ→]UDO[→Q]` → QNN custom op, via `TryUdoFusions` and `ModelSettings::udo_packages` |

## 8. Common Pitfalls (fusion-specific)

1. **Double-claiming nodes.** Use the §3 helpers and check ownership for any dedicated sequence traversal. For patterns where siblings share an upstream node (N MatMulIntegers sharing one DQL), later siblings must detect the existing claim and skip re-claiming it.
2. **Wrong target NodeUnit.** `GetTargetNodeUnit` determines the group's slot in the topological sort — a group is appended to the sorted list when the NodeUnit walk reaches its target ([qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc)). (It does **not** control whether/where emission happens — every group is emitted unconditionally.) Picking a target upstream of where inputs actually converge can place the group before a producer it depends on.
3. **Forgetting the QDQ-start gate.** If your trigger op is normally a QDQ group, add it to the `SingleNode`-exception list in `TryQnnFusions()`, or `TryFusion` is never called.
4. **Mixed QDQ/float topology.** A pattern partially wrapped in standalone Q/DQ silently changes numerics — copy GELU's `WarnAndFailOnStandaloneQdq` guard and bail. Also handle exporter-duplicated tensor names (`/duplicated`) when comparing the root input.
5. **Skipping the validate gate in `TryFusion`.** Claiming NodeUnits without running `ValidateOnQnn` before construction can strand a pattern the backend can't compile: marked supported in Phase 1, fails in Phase 2, aborting `Compile`. The gate may live textually in `TryFusion` or in the shared body called from it — but it must run before the group is returned. Use SequenceAt's complete lowering checks as a multi-operation example (§5).
6. **Ordering among fusions sharing a start op.** More specific patterns must precede general ones — first non-null wins.
7. **Validation/creation IODef drift.** When the pattern is sandwiched in DQ/Q, validate against the *outer* (quantized) tensors but emit against the *inner* (float) tensors — keep two IODef sets like GELU.
8. **Graph-output / multi-consumer leaks.** Check the guarantees of the selected helper; parent walkers and sequence traversal require explicit boundary checks (§3). Fusing a node whose intermediate output is consumed elsewhere corrupts the graph.
9. **Constructor throwing.** Some constructors `ORT_CXX_API_THROW` on wrong NodeUnit count. `TryFusion` must fail soft (`nullptr`), so only construct with the exact expected count.

## Files Worth Reading Before You Start

- Interface + lifecycle: [qnn_node_group.h](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.h)
- Dispatcher, registry, double-claim logic: [qnn_node_group.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/qnn_node_group.cc)
- Traversal helpers: [utils.h](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.h) / [utils.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/utils.cc)
- Simplest end-to-end template: [dq_q_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/dq_q_fusion.cc)
- Multi-variant + QDQ-aware template: [gelu_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/gelu_fusion.cc)
- Shape-math + params template: [channel_shuffle_fusion.cc](../onnxruntime/core/providers/qnn/builder/qnn_node_group/channel_shuffle_fusion.cc)
