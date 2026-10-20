# Project collaborator access

## Objective and authorization
Grant esolanomo@ucenfotec.ac.cr developer access to EnergyWise resources only. User explicitly chose developer (push code; edit/run project jobs/deployments), authorized existing GitHub/Databricks CLIs and OAuth refresh. No account/workspace administration, unrelated resources, ownership transfer or credential sharing. Use additive ACL changes and preserve existing principals. No job runs, schedule activation, compute creation or app deployment to verify access.

## Environment and recovery
Databricks dev OAuth refreshed successfully; known authorized host https://dbc-930b1420-7969.cloud.databricks.com, workspace7474648966717601. Target is not currently provisioned according to exact workspace SCIM lookup. GitHub caller has admin on AndresACV/energywise-ai; exact public-email lookup has zero matches, which does not establish no account. Supported collaborator REST requires actual GitHub username; do not guess from email. Existing production-hardening dirty work must remain untouched. Native review remains globally disabled by user.

## Tasks
- [x] CA1 Provision exact collaborator workspace identity with workspace/SQL access entitlements only; no admin groups or account roles. Verify existing identity first to avoid duplicates. Route: parent bounded CLI config change; exact identity known.
- [x] CA2 Add developer ACLs only to five exact project jobs, app, Genie, project source directory, MLflow experiment, warehouse and exact UC project schema/raw/model; parent catalog usage only. Route: delegated read-only scope map then parent native CLI mutations. Check permission levels and preserve existing ACLs. Do not transfer model ownership merely to permit direct alias edits; owner-run project jobs retain their run-as identity.
- [ ] CA3 Independently read back identity, effective project access and grants; invite repository write collaborator after verified GitHub login is known. Route: fresh verifier, no new broad privileges. Record invitations as pending until accepted; do not equate ACL readback with collaborator sign-in.

## Checks and boundaries
Before mutation, read exact current identities/resources/permitted levels. After each additive operation, inspect response; uncertain write outcomes require readback before any retry. Verify 5 jobs, app, Genie, warehouse, exact directory/experiment, catalog USE_CATALOG, schema developer privileges, raw volume read/write and registered-model developer privileges where supported. Preserve parent personal-home permissions and existing global/default groups. If workspace default inherited access is broader, report it; do not silently change global ACLs. No source changes or blanket staging, no push/merge. Runtime sign-in by collaborator and GitHub acceptance remain external evidence.

## Next step
Finish read-only resource/UC map, provision exact email identity, then apply additive verified project ACLs. GitHub username remains critical missing input; no invitation sent yet. Engram mirror pending readback.

## Critical scope blocker — live verified
Databricks OAuth refresh succeeded and the known host/workspace was verified. Exact target workspace SCIM lookup is empty. Parent independently read catalog workspace ACL: account users has ALL_PRIVILEGES, EXTERNAL_USE_SCHEMA and MANAGE. CLI users create help states a new workspace user is also added to the Databricks account. Thus provisioning could activate catalog-wide inherited access beyond EnergyWise; narrow new ACLs do not remove inheritance. Do not provision or silently revoke existing global/default grants under project-only authorization. CA1/CA2 are blocked on explicit acceptance of that broader inherited access or an authorized isolation approach. No invitations, users, grants, memberships, owners, schedules or jobs changed.

Verified project experiment ID1117718956974898 and source directory ID3197951994070374. All5jobs/app/Genie/warehouse/schema/raw/model exist; native permission levels verified. Existing warehouse users CAN_USE preserved. Model ownership unchanged; direct alias control is separate from developer job access. GitHub REST invitation still needs actual verified login; no documented email parameter, public email lookup0doesnotproveaccountabsence. Native browser invitation by email is a supported alternative, not executed.

## Inherited-scope consent resolved
User answered yes on 2026-10-15 to the critical question explicitly naming existing workspace catalog-wide inherited access. Proceed with creating exact target and EnergyWise-specific direct developer ACLs, preserving existing catalog/account defaults. This acceptance does not authorize account/workspace admin groups, ownership transfers, unrelated direct grants or global ACL changes. CLI authentication verified again; exact target user lookup remains absent before creation.

## Applied access and observed evidence — 2026-10-15
CA1 completed by parent and independently read back by access executor: exact user id `72189382206370`, active, only explicit `workspace-access` and `databricks-sql-access` entitlements; no explicit admin memberships returned. Native review remains disabled.

CA2 route: delegated direct configuration executor; no implementation/source edits. Ten additive ACL updates returned success and exact-target readbacks confirmed:
- Five jobs `474336538870912`, `889963927626829`, `1034467809609231`, `385329435102612`, `649965319100309`: `CAN_MANAGE`.
- App `energywise-ai`: `CAN_MANAGE`.
- Genie `01f1c83738801d06a6dd6892e0becfa2`: `CAN_EDIT`.
- Warehouse `6057f5d4b4548ed1`: `CAN_USE`.
- Experiment `1117718956974898`: `CAN_EDIT`.
- Exact bundle project directory `3197951994070374`: `CAN_MANAGE`; no parent personal-home grant.

Four additive UC updates returned success and direct grant readbacks confirmed:
- Catalog `workspace`: `USE_CATALOG`.
- Schema `workspace.energywise_dev`: `USE_SCHEMA`, `SELECT`, `MODIFY`, `CREATE_TABLE`, `CREATE_MODEL`, `CREATE_VOLUME`.
- Volume `workspace.energywise_dev.raw`: `READ_VOLUME`, `WRITE_VOLUME`.
- Model/function `workspace.energywise_dev.demand_forecaster`: `EXECUTE`, `CREATE_MODEL_VERSION`, `APPLY_TAG`.

The executor compared each pre-update ACL/grant principal and permission against its post-update readback; existing entries were preserved. A final ten-target ACL readback confirmed all intended levels. Model owner remains `andres.calvo5@ulatina.net`. No ownership/run-as modifications, account/workspace admin roles, unrelated direct grants, job runs, schedule activation, deployments, or compute creation were performed. Existing catalog-wide account-user inheritance remains unchanged and was explicitly accepted by the user before provisioning.

No invitation-email delivery, collaborator sign-in, or direct model-alias promotion is claimed. Direct alias edits retain the existing model-owner requirement; no ownership transfer occurred. GitHub remains pending the actual collaborator login. CA3 fresh independent parent/verifier readback is pending. No commit or push was performed by the access executor; existing production-hardening changes remain untouched. Engram mirror requires parent synchronization/readback.

## Current next step
Parent to run the independent CA3 readback and resolve the actual GitHub login; do not repeat successful provisioning or ACL mutations.
## Databricks applied and independently verified
Created active user72189382206370 with workspace/SQL entitlements and no admin group/role. Applied 10 additive project ACL targets and4UCscopes; executor per-operation in-memory comparisons preserved previous principals and owners. Independent verifier readback22/22 passed: exactidentity+entitlements/noadmins,all10directACLtargets,all4directUCscopes,knownmodelownerandcurrent5jobrun-asowner,acceptedworkspacecataloginheritance. Parent app-permission spot check passed. No before-state snapshots persisted, so independent retrospective preservation of every previous principal/run-as is not proven beyond executor comparisons. No user sign-in or notification-email delivery claimed.

CA1/CA2 completed; Databricks part ofCA3 completed. GitHub invitation remains pending actual verified GitHub username: official collaborator REST requires login and exact public email search returned0. No GitHub invitation sent, no forcepush/main/sourcepublishing. Source-production edits remain preserved, no deployment/job/schedule changes. Next critical input: collaborator GitHub login only; do not ask role/inheritance/auth again.

## Additional developer identity
User explicitly requested solano.eric@icloud.com receive the same access as esolanomo@ucenfotec.ac.cr, including the previously disclosed and accepted workspace catalog inheritance. Exact target lookup absent, dev OAuth/host verified. User then explicitly instructed all work on main and no subagents; parent switched to main without resetting/stashing unfinished edits. Apply only same project developer ACLs/UC scopes, no account/workspace admin or ownership transfer. GitHub email alone is not a supported CLI invite identity; no guessed username. Preserve all existing principals and source edits.
- [ ] CA4 Provision and grant solano.eric@icloud.com equivalent developer access, with baseline snapshots and direct parent verification.

## Additional identity completed — direct parent execution
- [x] CA4 Created active solano.eric@icloud.com,userID70672305175627,workspace-access/databricks-sql-access entitlements. Direct parent CLI update/readbacks verified same10projectACLtargets and4UCscopes as firstcollaborator. No subagents used,alllocalworkonmain.
- Fivejobs+app CAN_MANAGE;Genie+experiment CAN_EDIT;warehouse CAN_USE;exactprojectbundledirectory CAN_MANAGE. DirectcatalogUSE_CATALOG;projectschemaUSE_SCHEMA/SELECT/MODIFY/CREATE_TABLE/CREATE_MODEL/CREATE_VOLUME;rawREAD_VOLUME/WRITE_VOLUME;registeredmodelEXECUTE/CREATE_MODEL_VERSION/APPLY_TAG.
- Persisted before/afterJSONACL/grant snapshots for all14targets under parentthreadwork/accesshelpers-solano-eric. Per-operation setcomparison confirmed every pre-existing other-principal permission/grant remains present. No ownership/globalACL/runas/job/schedule/deploy/computechanges. Accountuserscataloginheritanceunchanged,asauthorizedsameaspreviousidentity. No account/workspaceadminassigned.
- GitHub exactemailsearchreturned0;actualGitHubloginstillrequiredforCLIinvitation. No GitHubinvitation sent for eitheremail;noaccountguessed,noidentitymergingassumption. Noemaildelivery/collaboratorsign-inclaim.
- ParentfreshappstatusRUNNING/computeACTIVE;origin/mainSHAec2ed34verified. Unfinishedsourcehardeningeditsandoperationalrecordsremainlocal/unpublished;nosourcecommitsorpushinthisaccessoperation.
