# Snapshot Routing Result

The standalone internal-symbol Snapshot runner exports `accuracy_routing.json` by passing
`--emit-routing-result=<path>` to `run_snapshot_routing.sh`. The runner exports
its testcase-level selection on exit. Exporting does not change its
test filter or exit code. Output preparation and export failures log a warning
and retain the original test execution. Reused local output files are cleared
when preparation succeeds, and new results are replaced atomically.

## Shared Linux CI and coverage flow

The active Ubuntu internal-symbol caller and instrumented coverage job share
`qcom/scripts/linux/qnn_test_stages.sh` for provider execution, tier scopes, version resolution,
verdict export, and Accuracy/Integration selection:

```text
Aligned golden preparation
  -> Non-Snapshot/Accuracy/Integration provider tests (legacy, Component)
  -> Ordinary unpaired Integration
  -> Snapshot / Session Snapshot
  -> Verdict JSON
  -> Testcase-level Accuracy or Integration selection
  -> Selected Accuracy and paired Integration execution
```

The ordinary Linux job retains its existing model suites between baseline
validation and the dedicated Snapshot/Accuracy runner. Its baseline filter
excludes Snapshot, Accuracy and Integration, which the dedicated runner owns. Coverage retains
its QNN-only baseline scope and executes every stage using its instrumented
binary, without resetting counters between stages; coverage collection follows
all test phases. The baseline scopes differ intentionally, while both use the
same tier exclusions and the same selector.

`export_snapshot_routing.py` builds evidence and `select_tests_from_routing.py`
validates the current invocation's verdict, full registered target inventory,
versions, source SHA, and required Snapshot pairs before emitting a filter.
Both report loading and routing-only failure classification use the same
report-health checks, including root/suite error counts and testcase errors,
even when the provider process exits zero. An unsuccessful or missing runner
outcome, or a crash/timeout Snapshot exit, cannot authorize target skips.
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
| `integration_decisions` | Integration identity (`integration_test_id`), exact paired Snapshot identities, evidence status, and observed runner action |
| `payload_sha256` | SHA-256 of UTF-8 compact JSON for all other fields, with keys sorted recursively |

`snapshot_test_ids` contains only the paired testcase, not the entire operator
group. OpBuilder and Session Snapshot suites map to the corresponding Accuracy
suite by preserving the variant suffix and exact testcase name. Only one graph
tier can own an identity. Cases without an exact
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

This flow routes local Linux Accuracy and paired Integration tests. It supplies no Windows consumer or target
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

The shared runner starts from all registered Accuracy and Integration cases in
the requested scope. Compare mode skips a case only when its single registered
exact Snapshot partner is a trusted match and the golden versions/profile are valid.
Missing, skipped, malformed, or unmapped evidence retains execution. Selection
failure falls back to the remaining scoped target filter. Artifact publication
failure does not change selection. `--force-targets` and `--generate-goldens`
always run the full scoped Accuracy and Integration universe.

Coverage uses the same exporter and selector as the ordinary runner. Its
`generate_coverage.sh --force-targets` option retains Snapshot execution and
runs the full target universe for coverage baselines. Explicit skip and
single-filter diagnostic modes remain available. Golden drift is a routing
signal; genuine Snapshot failures retain full target fallback and fail the
job after the coverage report is generated. Operator filters remain scope
selectors.

The current `linux-x86_64-htp-simulator` namespace does not establish a v73
execution profile. `producer.target_htp_arch` is therefore null. Windows ARM64
v73 consumption requires explicit architecture evidence and simulator/device
equivalence before any target skip can be enabled. This exporter never infers
architecture from a profile label.

Windows and Linux ARM64 Integration tests continue under their existing execution
policy. Per-operator legacy disposition is separate from artifact publication.

## CI test reports

Both Linux entry points retain the original GTest JSON and routing JSON and
convert the same execution results into JUnit XML under
`snapshot_accuracy_results/`. Conversion does not execute tests again. Accuracy
and Integration cases skipped by routing appear as skipped, rather than passed; unobserved run
cases are not invented. Missing or malformed evidence cannot publish an empty
passing report.

CI publishes Accuracy and Integration in the existing target report, plus a separate non-gating Snapshot report, and
archives JSON together with XML. Snapshot drift remains visible without becoming
an additional CI failure gate; the runner retains its existing exit-code rules.
Only successfully generated fresh XML paths are exposed as step outputs. Report
conversion failures warn and preserve the original test verdict.

## Missing graph partners

Both Linux entry points validate reverse completeness against the registered,
scoped testcase inventory. Every unambiguous Snapshot requires an executable Accuracy or Integration
partner with the same testcase name and variant, including trusted matches.
Missing partners (including an empty target inventory) are setup failures;
passing unrelated Accuracy cases or running zero cases cannot clear them.
Coverage still collects its report before returning failure.

The target inventory accepts all `QnnAcc_*` and `QnnInteg_*` suites. Cases without an exact
Snapshot pair are unmapped and always run; accepting independent suites does
not broaden the exact pairing or trusted-match conditions required for skips.

## Integration routing opt-in

The suite grammar is:

```text
QnnSnapshot_<group>_OpBuilder[_<variant>]Test
QnnSnapshot_<group>_Session[_<variant>]Test
QnnAcc_<group>_Accuracy[_<variant>]Test
QnnInteg_<group>_Integration[_<variant>]Test
```

`group` is a logical routing group, not a filename or owning builder. Group,
variant (including its absence), and full testcase name must match exactly.
Case parameter suffixes are never removed. For example:

```text
QnnSnapshot_Foo_Session_HTPTest.UnsupportedAttributeIsRejected
QnnInteg_Foo_Integration_HTPTest.UnsupportedAttributeIsRejected
```

The parser removes only the tier prefix and final `Test`, then enumerates every
legal tier-token split. Group and variant may contain underscores; the variant
must be absent or a nonempty underscore-prefixed word. Exactly one split is
required. For example, `QnnSnapshot_Foo_OpBuilder_Bar_Session_HTPTest` has two
valid splits and cannot authorize a skip. No extra naming restriction is imposed.
An ambiguous name also blocks skips for its possible competing identities; the
parser cannot silently discard it to make another partner appear unique.

Parameterized suite instantiation prefixes are retained separately: in
`Cases/QnnSnapshot_Foo_Session_HTPTest.Case/U8`, `Cases` is part of the identity
and `Case/U8` is the full testcase name. Graph and partner must have the same
instantiation prefix. Filters include both prefixed and unprefixed suites.

Each eligible identity has exactly one graph (OpBuilder or Session) and one
partner (Accuracy or Integration). Multiple graphs, competing Accuracy and
Integration partners, or ambiguous name splits never authorize skips. This
intentionally tightens the previous behavior that allowed two graph tiers to
jointly authorize an Accuracy skip; targets still execute on collisions.
The eligible pairing set satisfies `Snapshot + Session Snapshot == routed
Accuracy + routed Integration`. Component and general/unpaired Integration are
excluded. Equal totals never replace exact testcase pairing.

Naming alone cannot authorize a skip. Digest, invocation/source identity,
successful complete selection, compare mode, QAIRT/ORT versions, golden profile,
and trusted matching graph evidence still have to pass the existing checks.
Drift, absent, untrusted, incompatible, or ambiguous evidence retains execution.
Both full-execution modes also retain Integration: `--force-targets` and
`--generate-goldens` keep every target in the requested scope.

The runner inventories targets before execution. Unpaired Integration (including
`QnnInteg_OrtApiTest`, opt-in names with no graph, and competing partners) runs in
the ordinary Integration stage; paired Integration and all Accuracy run in the
post-Snapshot stage. These sets are disjoint. If inventory fails, the ordinary
stage does not start and the post-Snapshot stage runs the full target scope. If
selection fails later, only the remaining routed set falls back to full execution.
The existing missing-partner setup failure is retained for unambiguous graphs;
pairing collisions do not add a failure gate and never authorize skips.

Coverage shares this partition, includes all stages in one counter capture, and
still runs Integration with `--skip-accuracy`. Single-filter diagnostic mode
continues to execute only the requested filter. No Windows or Linux ARM64 routing
filter is introduced by this change.

Artifact filenames, `accuracy_decisions`, modes and existing field names remain
unchanged; `integration_decisions` is additive. The local selector validates both
decision inventories and recomputes exact pairing instead of trusting actions.
The active callers also validate the full registered Snapshot inventory. Ordinary
Integration ownership comes from those registered inventories, not artifact hints.
The same-checkout contract still applies; no schema-version negotiation is added.
Any future cross-platform consumer must explicitly implement Integration before
using its decisions. Existing Accuracy-only consumers must not interpret them as
Accuracy authorization.

The golden publisher retains its passing-group policy and reads the existing
post-Snapshot `accuracy_results.json`. `filter_passing_routing_groups.py` uses the
same suite parser for Accuracy and paired Integration. A failed or unexecuted
paired Integration blocks its group even if Accuracy passes; an Integration-only
group can supply passing evidence. General Integration is not publication evidence.
Ambiguous suites block their possible groups instead of silently being ignored.

`integration_results.json` records ordinary Integration; `accuracy_results.json`
records routed Accuracy and Integration. The JUnit converter merges both into the
existing `accuracy.results.xml`, retaining executed assertions and reporting
routed skips as skipped. Duplicate executed testcase identities are rejected.
Missing run observations are not invented. Conversion remains non-gating and
does not block raw JSON publication. This change adds infrastructure only; it
does not migrate legacy tests, create graph tests, change EP contracts, or update
the migration skill.

## Naming compatibility

Primary entry points use Snapshot/target names. The former selector, runner and
passing-group script paths remain small compatibility entry points.
The exporter keeps its implementation in `export_accuracy_routing.py` because
migration validators fingerprint that file's bytes; `export_snapshot_routing.py`
is its neutral entry point. There is one implementation.
Python aliases `read_snapshot_report` and `check_accuracy_completeness` remain
available for existing imports, including the migration validator's exporter path.
The migration skill and its validators are unchanged.

Use `--target-list`, `--check-graph-partners` and `--force-targets` in new commands.
Their former Accuracy options remain accepted aliases. The force-run artifact
mode stays `force_accuracy` for consumer compatibility. `--skip-accuracy` continues
to skip only Accuracy, while Integration executes.

Linux CI uses `QNN_UT_SNAPSHOT_ROUTING`; the old
`QNN_UT_TWO_PASS_SNAPSHOT_ACCURACY` environment variable is still supported.
The shared target scope is `QNN_TARGET_SCOPE`; `QNN_ACCURACY_SCOPE` remains an alias.
JUnit publishes `target_junit_path` and the former `accuracy_junit_path` alias.
Existing JSON/XML filenames, report directories, Actions check names,
`accuracy_decisions`, and `accuracy_test_id` retain their contracts.
