# EnergyWise completion

## Objective and authorization
Resume the recovered EnergyWise prototype and deliver a verified Databricks App, preserving all interrupted work. Original thread 860dc39c-37d2-4f54-bef1-e932a8cd9bc5 explicitly authorizes dev OAuth, Apps/Genie deployment and configuration. User message 70bac0c5-d8c6-4b94-b8f6-9240028af061 approves proposed ingestion and continuation. No new expensive compute, broad privileges, unrelated resources, or remote publishing.

## Scope and constraints
Authorized host: https://dbc-930b1420-7969.cloud.databricks.com; workspace 7474648966717601; schema workspace.energywise_dev; warehouse 6057f5d4b4548ed1; Genie 01f1c83738801d06a6dd6892e0becfa2; app energywise-ai. Historical CEC observations, forecasts, synthetic planning, and approximate travel must remain distinct. Preserve the 50 pre-existing modified/untracked paths. No duplicate servers. Feature branch codex/energywise-completion. No push or PR is needed for app deployment.

## Recovery evidence
Original history recovered read-only from T3 statev2.sqlite. No project AGENTS.md, skill registry, or prior task file found. RDD initially used the default ON mode; user has now explicitly disabled it globally (disabled/unmanaged). No authoritative runtime Engram session identity supplied; omit session_id. Historical commands are evidence only.

## Tasks
- [x] EW1 Correct overview replay period labels and origin-aligned baseline; replace broad Ruff ignore without changing Genie instruction text; add deterministic regression coverage.
  - Route: delegated direct; app logic plus tests and lint config require a writer.
  - Acceptance: observed failing regression before implementation, passing afterward; Ruff and offline tests pass; no claim that a historical replay predicts the current future.
  - Implementation observed: replay mode, map and KPI identify simulation origin and real horizon; forecast total follows selected regions, with a trailing-12-month baseline ending at that origin for the same counties. Missing, duplicated, partial, null/nonfinite or zero-baseline windows produce no percentage. Historical year/sector/region map behavior is retained, and absent prior calendar years no longer crash the statewide context KPI.
  - RED: `uv run --no-sync pytest tests/test_app_overview.py` before implementation: 8 failed, 1 passed, including incorrect -89.0% instead of +10.0% and misleading next-12-month label.
  - GREEN after Ruff normalization: focused overview suite 15 passed; `uv run --no-sync ruff check .` passed; `uv run --no-sync pytest` 96 passed, 1 network deselected, 3 dependency deprecation/future warnings (34.96s).
  - Independent-verifier correction: forecast completeness is now enforced before total/map/chart aggregation, not only before the percentage. The expected county population comes from selected historical scope, never from forecast rows. Incomplete, duplicate, null/nonfinite or missing-entire-county forecasts display `Unavailable`; no prediction charts/maps are rendered. A complete region-specific selection remains valid.
  - Correction RED: added six deterministic cases; `uv run --no-sync pytest tests/test_app_overview.py` observed 6 failed, 15 passed before the correction. GREEN after normalization: 21 passed; full offline suite 102 passed, 1 network deselected, 3 existing dependency warnings (37.14s); Ruff passed. At that checkpoint, commit/review/live checks remained pending; deployed live checks are now recorded below, with final ordinary independent verification now passed as recorded below.
  - Genie `INSTRUCTIONS` captured by AST before/after, identical 1610 characters; SHA256 `8ff325560ca9908a8e702a97944f95db1c5bc493bce6f88909307ac846bc8391`. Adjacent literals remove the need for any E501 exemption; inaccurate broad-ignore comment removed.
  - Boundary: six scoped paths only (app/app.py, app/lib/overview.py, tests/test_app_overview.py, scripts/create_genie_space.py, pyproject.toml, this record). app/lib/data.py untouched. No server, remote operation, native review or commit by writer. Live application spot checks are now recorded below; final ordinary independent verification has passed; EW1 is closed.
- [x] EW2 Deploy and verify the authorized App with warehouse, Genie, and minimum UC/volume access; perform actual browser QA and update stale documentation.
  - Route: delegated deployment plus parent browser inspection and independent verification; remote state and browser proof require bounded fresh contexts.
  - Acceptance: deployment SUCCEEDED, app RUNNING, six visible working pages, map/charts/tables, filters and Genie; actual app principal proven able to read required data; exact app URL and caveats recorded.
  - Deployment observed: app-only bundle plan created one app, zero resource updates/deletions; targeted `bundle deploy --select apps.energywise_app` succeeded without redeploying/running jobs. App uses default MEDIUM compute; no upsize or new warehouse.
  - Final deployment: `01f1c83d127d149c9e0cce9c97efea6e` SUCCEEDED; app RUNNING, compute ACTIVE; https://energywise-ai-7474648966717601.aws.databricksapps.com; authenticated `/_stcore/health` HTTP 200 `ok`, startup logs successful.
  - Snapshot proof: local/deployed SHA-256 match for app.py, lib/overview.py, lib/data.py, lib/genie.py, requirements.txt and .streamlit/config.toml. First deployment captured the earlier correction; exactly one additional app-only deployment captured the final completeness fix.
  - Principal and access: app client `cad5f9c9-1d3d-4681-9b1f-63d639f93cd7` (numeric `73972597348418`); warehouse CAN_USE, Genie CAN_RUN and raw volume READ_VOLUME bindings. Direct grant readback confirms USE_CATALOG workspace, USE_SCHEMA workspace.energywise_dev, READ_VOLUME raw and SELECT on exactly 25 app/Genie targets (listed in docs/deployment.md); no catalog/schema-wide SELECT or writes.
  - Browser verification now observed: all six deployed pages populated without UI exceptions; actual county map, overview replay controls, Bay Area forecast filter, FL/H1 tables, continuous history and service-scenario switch worked. Live deployed Genie generated SQL and a nonempty result without fallback, proving the exercised app-principal SQL/Genie paths. Visual inspection was limited to a narrow 428 px viewport; long Plotly titles may clip and maps are small. final ordinary independent verification has passed; EW2 is closed.

## Verification already observed this session
- Ruff passes.
- Current offline pytest: 102 passed, 1 network deselected; focused overview suite 21 passed. Earlier 81/96-pass runs predate the added regressions.
- Real-data network pytest: 1 passed.
- Bundle validate dev: Validation OK.
- Six AppTest pages pass; first question answered by live Genie, not fallback.
- Direct live Genie: generated SQL and one nonempty row.
- Schema contains 33 expected tables/views; 58 counties, 11832 actual monthly rows (2008-2024); full-history forecasts for 2025, not measurements.
- Five FL clients, 40 rounds; continuous replay has promotions and rejected candidate evidence.
- Initial pre-deployment App lookup returned NotFound; superseded by the final SUCCEEDED/RUNNING deployment record above. User-authenticated tests do not prove every app service-principal query.

## Delivery and commit boundaries
The recovered implementation is preserved byte-for-byte in cohesive local work-unit commits on codex/energywise-completion. The user delegated strategy selection: auto-chain / feature-branch-chain, preserving main. The one-pass slicing keeps integrated tests/docs with behavior; oversized units are recorded honestly rather than fragmented artificially. No push, PR, merge or remote publication is authorized by these local checkpoints.

## Completion
EW1/EW2 and SC1–SC8 are complete under ordinary verification. All eight source
work units are committed on `codex/energywise-completion`; `main` remains
`749e3aa569f7175cf4dbed52fe7ed1fa98bf60ed`. Native review is explicitly
**disabled/unmanaged**, not approved. No push, PR or merge occurred. The final
passive documentation closure commit is identifiable from Git log; this document
does not attempt to embed its own commit hash. Parent owns final Engram mirror
readback and user handoff, not further implementation.

## Browser QA evidence (2026-10-14, America/Costa_Rica)
The initial official Databricks sign-in redirect was resolved by user sign-in;
no authentication bypass or credential handling occurred. All six deployed
pages populated without UI exceptions. Parent observed the real county map,
overview historical/replay controls (Dec 2024 origin, Jan–Dec 2025 horizon,
281.0 TWh, -0.6% vs trailing 2024 actuals), visible Bay Area forecast filter,
FL five clients / 40 rounds / selected 22 with H1 tables, continuous nine
candidates / four promotions / champion v7 / Dec 2024 clock, and synthetic
service scenario switching from 131 min / 38.2% to baseline 228 min / 24.6%.
Genie generated SQL over v_county_consumption_annual and returned southern /
2449497.314406591 GWh without fallback. These observations establish the
exercised app-principal SQL/Genie paths, not every possible query. Screenshot
inspection was limited to a narrow 428 px viewport: long Plotly titles may clip
and maps are small; broad desktop/mobile visual correctness remains unproven.

## Latest functional evidence
Final independent ordinary verification passed: Ruff; offline pytest 102 passed,
1 network deselected (28.35s; three existing Typer/Click/Ray warnings); network
pytest 1 passed (2.66s); offline lock check resolved 174 packages; offline wheel
build included 44 Python modules and four valid entry points; bundle validation
passed. Nine local Markdown links resolved. Parent spot check: focused overview
21 passed (0.49s). The eight source commits are Conventional Commits without
coauthor or AI attribution; no ignored credentials/data are tracked. A bounded
secret-pattern scan found zero matches, not an exhaustive security audit.

Fresh authorized development-app readback confirmed RUNNING / compute ACTIVE,
deployment `01f1c83d127d149c9e0cce9c97efea6e` SUCCEEDED, authenticated health
HTTP 200 `ok`, exact configured bindings, and all six local/deployed file hashes
matching. Dated six-page browser proof is above. Existing-environment tests,
offline lock validation and wheel construction do not prove a clean installation,
restart persistence, load capacity or production hardening. Source bytes remain
unchanged through this documentation closure.

## Source handoff decision resolved
User delegated the delivery choice on 2026-10-14: auto-chain / feature-branch-chain, preserving main. Earlier untracked-selector/preflight attempts and SC1 consent are historical context, not current instructions. The user explicitly disabled review globally and requested continuation. No further native review operation or consent is to be run; ordinary checks govern these local checkpoints.

## Source checkpoint chain
User delegated strategy selection: auto-chain / feature-branch-chain. Current branch codex/energywise-completion; main remains unchanged. No PR, push, or merge. One honest slicing pass produced eight cohesive units; approximately 6402 authored lines plus164 generated lockfile lines. Several integrated test/app units exceed400; preserve tests/docs and report size:exception recommendation if PRs are requested, rather than artificial fragmentation. Intermediate slices and final tests use the existing environment; offline lock/wheel checks passed, but clean-install reproduction was not performed.

- [x] SC1 Regional ingestion/geospatial compatibility (323 lines). Paths: common/regions.py,common/geo.py,ingestion/boundaries.py,jobs/spark_io.py,jobs/ingest_medallion.py under src/energywise and tests/test_boundaries.py,tests/test_job_helpers.py,tests/test_geo.py. Existing ingestion/data-source docs remain applicable. Delegated verification:11 focused tests passed,Ruff8paths passed,diffcheckclean. Rollback: regional/geospatial support and ingestion helper refactor together; no remote reversal. Review disabled/unmanaged by explicit user instruction.
- [x] SC2 Chronological forecasting primitives (425 lines),dependsSC1. baselines/evaluation/features/metrics/recursive and test_forecasting_core.py. Keep integrated tests intact.
- [x] SC3 Regional/FedAvg experiment (961 lines),dependsSC1-2. model,simulation,experiment,tracking,train_forecasting,localexperiment,test_torch_models.
- [x] SC4 Historical replay/promotion (460 lines),dependsSC1-3. replay,continuous_learning,test_replay.
- [x] SC5 Synthetic operations/dispatch (699 lines),dependsSC1. optimization/evaluation,synthetic_ops,ops_fixtures,test_synthetic_ops.
- [x] SC6 Explainable allocation (1090 lines),dependsSC1,5. allocation/scoring/pipeline,optimize_service_centers,test_optimization,optimizationdocs.
- [x] SC7 Six-page dashboard (1524 lines),preparedtable runtime dependency. Complete app,overviewtests,smokeharness; rollback local source only,notdeployedapp.
- [x] SC8 Deployment/Genie/reproducible handoff (920 authored+164generated),dependsSC1-7. bundle/manifest/lock/resources,Geniescript/SQL,DBSQL/log/testhelpers,README/status/deploymentdocs,thisrecord.

Native review is disabled/unmanaged by user choice. Do not run assessment, preflight, START, STATUS, capture, consent or reactivation. Scoped staged-diff, credential-pattern and functional checks remain required.

## Current source checkpoint
SC1–SC8 are committed; their identities, tests and rollback boundaries are recorded
below. SC8 is `7af91f11021aaf6dc1985c28c999bb4ea1b6b39a` (16 paths). Main remains
`749e3aa569f7175cf4dbed52fe7ed1fa98bf60ed`. Earlier native candidate consent was
superseded by the explicit user-owned global OFF decision. Final independent
ordinary checks passed; no native approval, push, PR, merge or further remote
mutation is implied.

## User-owned review switch supersession
User explicitly requested `gentle-ai review mode disable` and continuation. Parent executed it; effective mode is OFF, decided GLOBAL, clone unset. Review status is **disabled/unmanaged**, never approved. The earlier SC1 consent is superseded by this user decision; no further native review, consent, decline, START or STATUS operation is required or authorized. Ordinary functional verification remains mandatory. EW1/EW2 are closed following final independent ordinary verification.

### SC2 committed verification
- Commit: `860c6d90a17f47873ecde19072360fee67ee75d0`; 425 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_forecasting_core.py`: 9 passed in 0.41s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC3 committed verification
- Commit: `b0fa5822f86a2ac75a1610a067173ad12eebc5f1`; 961 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_torch_models.py`: 4 passed, 3 warnings in 27.49s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC4 committed verification
- Commit: `dff28f6ca4917a2b8b4f43dc075b88184720f546`; 460 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_replay.py`: 6 passed in 1.59s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC5 committed verification
- Commit: `f0169630fdaa725a231ae094e4cc482516cabea6`; 699 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_synthetic_ops.py`: 13 passed in 0.80s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC6 committed verification
- Commit: `545ec5e7641526dca51e841a8ecc6d4da5415c68`; 1090 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_optimization.py`: 14 passed in 3.59s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC7 committed verification
- Commit: `34edcf72d80ce99ea456a6612c3161f22d60fe12`; 1524 authored changed lines; exact planned paths only; no credential/generated-data files staged.
- Check: `uv run --no-sync pytest tests/test_app_overview.py`: 21 passed in 0.60s; staged diff check passed; protected source/config/test bytes unchanged after commit.
- Review: disabled/unmanaged by explicit user request; no native approval claimed.
- Rollback: revert this work unit together with its tests/docs; later dependent units must be considered.
- Runtime harness: local deterministic tests above; prior dated 2026-10-14 deployed AppTest/browser evidence applies only to final integrated application, not isolated intermediate checkpoints. No new remote run.

### SC8 verification and checkpoint boundary
- Before final metadata/docs checkpoint: `uv run --no-sync ruff check .` passed; `uv run --no-sync pytest` 102 passed, 1 network deselected, 3 existing dependency warnings (31.07s); `git diff --check` passed.
- `uv lock --check` passed with `UV_OFFLINE=true`: 174 packages resolved in 26ms; no network, lockfile rewrite or environment change.
- SC8 commit `7af91f11021aaf6dc1985c28c999bb4ea1b6b39a` contains the exact planned 16 metadata/configuration/documentation paths and no generated datasets or credentials. The generated dependency lockfile is intentional.
- Review is disabled/unmanaged by explicit user choice. Final independent ordinary verification passed and EW1/EW2 are closed; no native approval is claimed.
- Protected 86 source/config/test files have identical pre/post SHA-256 aggregate `4178c3c4e34d20071729183076c5f93c28aa29078bdea5613855691ad28b2826`. Only documentation/task text changed during checkpointing.
- Rollback: this local metadata/docs configuration unit; do not infer remote resource deletion from Git rollback. Runtime evidence is the dated 2026-10-14 deployed AppTest/browser verification already recorded; no remote calls were made during source checkpointing.

## Eight committed work-unit rollback boundaries

These are local source rollback scopes, not instructions to execute a rollback.
Later dependent units must be considered together; reverting Git does not delete
or reverse deployed resources, grants, models or data.

| Unit | Commit | Local rollback scope |
|---|---|---|
| SC1 | `305d7e38a81f6cecea0b0bfa22a4b3a9663c8940` | Regional/geospatial helpers, boundary ingestion and Spark/job helper refactor with their focused tests |
| SC2 | `860c6d90a17f47873ecde19072360fee67ee75d0` | Chronological baselines, features, metrics, evaluation and recursive prediction with forecasting-core tests; depends on SC1 |
| SC3 | `b0fa5822f86a2ac75a1610a067173ad12eebc5f1` | Regional/FedAvg models, simulation, experiments, tracking and training entry points with Torch tests; depends on SC1–SC2 |
| SC4 | `dff28f6ca4917a2b8b4f43dc075b88184720f546` | Historical replay, continuous-learning job and promotion tests; depends on SC1–SC3 |
| SC5 | `f0169630fdaa725a231ae094e4cc482516cabea6` | Seeded synthetic operations and dispatch evaluation with fixtures/tests; depends on SC1 |
| SC6 | `545ec5e7641526dca51e841a8ecc6d4da5415c68` | Allocation/scoring/optimization pipeline and job with optimization tests/docs; depends on SC1 and SC5 |
| SC7 | `34edcf72d80ce99ea456a6612c3161f22d60fe12` | Six-page local dashboard, replay completeness helper/regressions and smoke harness; prepared-table runtime dependency; deployed app unchanged by local rollback |
| SC8 | `7af91f11021aaf6dc1985c28c999bb4ea1b6b39a` | Bundle/manifests/lock/resources, Genie script/views, DBSQL/log/test utilities and handoff docs/task record; depends on SC1–SC7; no automatic remote reversal |

Final passive documentation closure: the four allowed documentation paths only;
structural readback, local-link validation and local/staged diff checks apply.
Its commit is the final `docs:` entry in Git log, avoiding a self-reference loop.
