# Accuracy Routing Result

The standalone internal-symbol Snapshot runner exports `accuracy_routing.json` by passing
`--emit-routing-result=<path>` to `run_snapshot_accuracy.sh`. The runner exports
its testcase-level selection on exit. Exporting does not change its
test filter or exit code. Output preparation and export failures log a warning
and retain the original test execution. Reused local output files are cleared
when preparation succeeds, and new results are replaced atomically.

## Shared Linux CI and coverage flow

The active Ubuntu internal-symbol caller and instrumented coverage job share
`qcom/scripts/linux/qnn_test_stages.sh` for provider execution, tier scopes, version resolution,
verdict export, and Accuracy selection:

```text
Aligned golden preparation
  -> Non-Snapshot/Accuracy provider tests (legacy, Component, Integration)
  -> Snapshot / Session Snapshot
  -> Verdict JSON
  -> Testcase-level Accuracy selection
  -> Selected Accuracy execution
```

The ordinary Linux job retains its existing model suites between baseline
validation and the dedicated Snapshot/Accuracy runner. Its baseline filter
excludes both routed tiers, which the dedicated runner owns. Coverage retains
its QNN-only baseline scope and executes every stage using its instrumented
binary, without resetting counters between stages; coverage collection follows
all test phases. The baseline scopes differ intentionally, while both use the
same tier exclusions and the same selector.

The Linux archive-backed internal-symbol test job sets
`QNN_TEST_INPUTS_FROM_ARCHIVE=1` for golden preparation and routing. Version
resolution reads only the extracted `qairt-sdk.yaml` and producer ORT version.
Prebuilt inputs use the existing `ort-runtime-version.txt` stamp. Source inputs
use `ort-source-version.txt`, which does not enable prebuilt testdata validation.
The configured QAIRT manifest and source-built ORT version stamp are added only
to the Ubuntu x86_64 and manylinux ARM64 internal-symbol handoff archives; other
archives keep their existing prebuilt ORT stamp behavior. The full producer
CMake cache is not packed.
Missing version metadata disables golden gating and keeps Accuracy execution;
the consumer never follows the producer's absolute SDK or ORT paths. Native
builds and other platforms retain their existing version lookup. CustomOp SDK
identity validation remains separate and unchanged.

`export_accuracy_routing.py` builds evidence and `select_accuracy_from_routing.py`
validates the current invocation's verdict, full registered Accuracy inventory,
versions, source SHA, and required Snapshot pairs before emitting a filter.
Both report loading and routing-only failure classification use the same
report-health checks, including root/suite error counts and testcase errors,
even when the provider process exits zero. An unsuccessful or missing runner
outcome, or a crash/timeout Snapshot exit, cannot authorize Accuracy skips.
Neither job routes from operator groups or copies `runner_action` blindly.
The previous XML-only observation publisher and coverage-specific gate have been
replaced by this shared flow. Windows jobs and production artifact validation
remain on their existing paths.

CI creates a directory under `RUNNER_TEMP`, named `qnn-routing-<run-id>-<attempt>`.
If that path already exists, preparation warns and disables publication rather
than reusing or deleting it. Normal validation still runs. Only a successful export emits the
`routing_result_path` step output used by the upload action. Preparation or
export failure therefore cannot publish a previous result. An `always()` cleanup
step removes only the current directory after upload; cleanup failure warns.
The runner's normal `RUNNER_TEMP` cleanup provides an additional cleanup path.

The Actions artifact name is
`qnn-routing-linux-x86_64-<config>-py<python-version>-<run-attempt>`. Consumers must
also validate the embedded repository, checkout commit, workflow reference, job,
run ID, and attempt against the expected producer run.

## Contract

| Field | Meaning |
|---|---|
| `evidence_granularity` | `testcase`; evidence is paired by exact suite variant and testcase name |
| `decision_granularity` | `testcase`; describes local selection, not target eligibility |
| `producer` | Checkout SHA, Actions identity, actual build QAIRT/ORT versions, and downloaded golden profile |
| `golden_manifest` | Versions and profile read from the golden store; missing data is represented by null |
| `versions_match` | Both build versions match the manifest and the manifest supplies a profile |
| `mode` | `compare`, `force_accuracy`, or `generate_goldens` |
| `selection_complete` | Whether the runner completed trusted testcase selection; false on selection failure |
| `runner_exit_code`, `snapshot_exit_code` | Actual execution outcomes; baseline failure also invalidates the published CI result |
| `snapshots` | Registered in-scope Snapshot identities and observed `match`, `drift`, or `untrusted` status |
| `accuracy_decisions` | Accuracy identity, paired Snapshot identities with the same suite variant and testcase name, evidence status, and observed runner action |
| `payload_sha256` | SHA-256 of UTF-8 compact JSON for all other fields, with keys sorted recursively |

`snapshot_test_ids` contains only the paired testcase, not the entire operator
group. OpBuilder and Session Snapshot suites map to the corresponding Accuracy
suite by preserving the variant suffix and exact testcase name. If both tiers
contain that same case, both identities are listed. Cases without an exact
pair are `unmapped`; another case or variant cannot supply their evidence.

`accuracy_decisions[].runner_action` is `run`, `skip`, or `unknown` (selection did not
complete). It describes observed Linux testcase selection. An independently
matched case can skip even when another case in the same operator drifts.
Unpaired Accuracy cases remain in the full scoped run set. It does not grant target-platform eligibility. Evidence status
is independently `match`, `drift`, `untrusted`, or `unmapped`; a Linux skip with
missing or incompatible metadata remains untrusted for consumption.

The digest detects payload corruption. It does not authenticate a producer.
Consumers must obtain artifacts from the expected trusted workflow run.
Both job paths use `write_routing_result` for canonical JSON, digest generation,
staging-file naming, and atomic replacement.

Manifest versions must be nonempty strings, and the profile must be a valid
namespace identifier. Invalid nested values are normalized to null. GTest
`failures`, when present, must be an array of objects with string failure
messages; invalid nested evidence is untrusted. This validation never changes
the independently observed runner action.

## Initial Consumer Boundary

This flow routes local Linux Accuracy tests. It supplies no Windows consumer or target
skip policy. A later consumer must validate identity, required fields and types, mode, successful
execution, complete selection, versions, profile, and the registered target
universe, then join evidence to a reviewed target policy. Missing or incompatible
evidence must retain target Accuracy execution.

The initial contract requires producer and consumer scripts from the same
checkout SHA and artifacts from the expected workflow run and attempt. It does
not support consuming artifacts produced by another script revision. There is
no separate schema-version field or cross-version compatibility policy;
provenance and required-field validation remain mandatory.

### Testcase-level target skip rule

A target consumer starts from its full registered Accuracy scope and defaults
every testcase to `run`. It adds a testcase to the skip list only after all
artifact trust checks pass and the reviewed target policy supplies an eligible
mapping whose required Snapshot identities are all present and trusted matches.
The consumer must check the policy's complete required evidence set; a partial
producer pairing cannot establish completeness on its own.

Drift, missing evidence, an unmapped target case, or any validation failure
retains execution. One matched case may be eligible even when another case in
the same operator group drifts. Neither `runner_action=skip` nor
`runner_action=run` determines the target action. In shadow validation, the
consumer reports this proposed skip list while all target Accuracy tests run;
enforcement is a separate change.

This exporter supplies testcase evidence, not a target-authorized skip list.

## Local execution policy

The shared runner starts from all registered Accuracy cases in the requested
operator filter. Compare mode skips a case only when every registered exact
Snapshot pair is a trusted match and the golden versions/profile are valid.
Missing, skipped, malformed, or unmapped evidence retains execution. Selection
failure falls back to the full scoped Accuracy filter. Artifact publication
failure does not change selection. `--force-accuracy` and `--generate-goldens`
always run the full scoped Accuracy universe.

Coverage uses the same exporter and selector as the ordinary runner. Its
`generate_coverage.sh --force-accuracy` option retains Snapshot execution and
runs the full Accuracy universe for coverage baselines. Explicit skip and
single-filter diagnostic modes remain available. Golden drift is a routing
signal; genuine Snapshot failures retain full Accuracy fallback and fail the
job after the coverage report is generated. Operator filters remain scope
selectors.

The current `linux-x86_64-htp-simulator` namespace does not establish a v73
execution profile. `producer.target_htp_arch` is therefore null. Windows ARM64
v73 consumption requires explicit architecture evidence and simulator/device
equivalence before any target skip can be enabled. This exporter never infers
architecture from a profile label.

Target Integration and legacy E2E tests continue under their existing execution
policy. Per-operator legacy disposition is separate from artifact publication.

## CI test reports

Both Linux entry points retain the original GTest JSON and routing JSON and
convert the same execution results into JUnit XML under
`snapshot_accuracy_results/`. Conversion does not execute tests again. Accuracy
cases skipped by routing appear as skipped, rather than passed; unobserved run
cases are not invented. Missing or malformed evidence cannot publish an empty
passing report.

CI publishes Accuracy results and a separate non-gating Snapshot report, and
archives JSON together with XML. Snapshot drift remains visible without becoming
an additional CI failure gate; the runner retains its existing exit-code rules.
Only successfully generated fresh XML paths are exposed as step outputs. Report
conversion failures warn and preserve the original test verdict.

## Missing Accuracy partners

Both Linux entry points validate reverse completeness against the registered,
scoped testcase inventory. Every Snapshot requires an executable Accuracy
partner with the same testcase name and variant, including trusted matches.
Missing partners (including an empty Accuracy inventory) are setup failures;
passing unrelated Accuracy cases or running zero cases cannot clear them.
Coverage still collects its report before returning failure.

The Accuracy inventory accepts all `QnnAcc_*` suites. Cases without an exact
Snapshot pair are unmapped and always run; accepting independent suites does
not broaden the exact pairing or trusted-match conditions required for skips.

## Archive-backed Linux validation

Ubuntu x86_64 and manylinux ARM64 internal-symbol builds publish their
per-architecture archive through the shared `internal-symbol-test-inputs` action
after Artifactory uploads. A separate test job downloads and extracts that archive
plus shared testdata. Ubuntu prepares aligned goldens and runs the same baseline
and testcase routing flow; ARM64 retains its existing validation. Failed test jobs
can be rerun using retained Actions inputs without rebuilding.

Set `build_test_same_runner: false` when running internal-symbol tests for either
target. The CI callers already set this value; use it for manual runs as well.

See [Shared Linux CI and coverage flow](#shared-linux-ci-and-coverage-flow) for
the version metadata included in the archive. Native Linux `x86_64` retains its
existing same-runner build/test path; it has no internal-symbol archive/extraction
handoff.

Producer outputs are cleaned on the build runner after publication. Extracted
test outputs and goldens are cleaned on the test runner after result uploads.
Windows uploads use the archive already created by the build task; the shared
action does not repack it. Windows validation and production artifact settings
are preserved.

Routing evidence now records `producer.job = test` for Ubuntu Linux. Cross-platform
consumers must validate that actual job identity when adopting this workflow.
