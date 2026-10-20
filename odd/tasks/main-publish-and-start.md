# Publish main and restore application

## Authorization and scope
User explicitly requests latest changes on main pushed and existing EnergyWise app running. Existing origin/credential and dev Databricks OAuth scope are authorized. Promote exact latest verified committed branch HEAD ec2ed34b603da32b51edb52df6af65262b5ec14b by fast-forward only; no force-push or overwrite of newer remote commits. Preserve unfinished local production hardening and collaborator task records; do not publish incomplete audit-blocked dependency changes as production-ready. Native review remains off by explicit user preference.

## Tasks
- [ ] MP1 Verify exact committed snapshot independently (not dirty working tree); promote to origin/main, read back exact remote SHA and local main reference. Existing origin/main749e3aa is verified ancestor of committed HEAD; feature branch origin alreadyec2ed34. Checks: snapshot pytest/Ruff, git ancestry, remoteSHA. Route: independent verifier plus bounded parent Git state mutation.
- [ ] MP2 Start existing app energywise-ai in known devworkspace7474648966717601 with existing default compute only; verify ACTIVE/RUNNING and authenticatedhealth. Route: bounded parent CLI operation and readback. No new infrastructure/jobs/permissions, no billing/account changes. Initial app UNAVAILABLE/computeSTOPPED reports workspace or account status; one native start attempt in foregroundsession34159,5mdeadline. If account restriction persists, disclose exact blocker; no loop or account workaround.

## Proof boundaries
Uncommitted PH1 security/dependency work is incomplete and must be retained outside main. Snapshot verification isolates existing tested source while retaining existing environment (not new clean-install proof). App health is not six-page visual/Genie proof; prior deployment/browser checks dated earlier. Do not claim app running until fresh verified readback. No production release certification.

## Next step
Wait exact-commit snapshot verification and app-start result, then fast-forward main when checks pass, verify remote and record final evidence/limitations. No blanket staging or source rewriting.

## Completed evidence
- [x] MP1 Exact committed archive ec2ed34b603da32b51edb52df6af65262b5ec14b independently verified:101 offline tests passed,1 local-data-dependent test skipped,1 network test deselected; Ruff and committed-range whitespace check passed. Source imports proven archive-local,existing environment not clean install. Optional wheel build not run because build/hatchling unavailable in verifier environment. Parent repeated committed-range diff check.
- [x] MP1 origin/main fast-forward pushed749e3aa..ec2ed34 without force. Remote refs/heads/main SHA and local main both ec2ed34b603da32b51edb52df6af65262b5ec14b. Existing featurebranch also points there. No dirty production-hardening source/config included or overwritten; local edits preserved.
- [x] MP2 Existing app start succeeded,computeACTIVE; automatic startup deployment01f1c8f535d81d04a575193c91972f8b SUCCEEDED and applicationRUNNING. Independent authenticated healthHTTP200,text/plain,exactbodyok,redirectsdisabled. Parent freshstatusspotcheckRUNNING/ACTIVE.
- Source proof from immutable active deployment against committed archive:app.py,lib/overview.py,lib/data.py exactSHA256match;lib/genie.py,requirements.txt,.streamlit/config.toml identical afterCRLF-to-LFnormalizationonly. Deployedrequirementsarecommittedversion,notunfinishedlocalPH1export. No live visual/Genie rerun in this operation; prior browser evidence remains dated.

## Final boundary
Requested verified main promotion and existing app restoration completed. Unfinished production hardening remains local/unpublished,not production-ready. No forced push,newcompute,jobrun,warehouseoperation,permissionchange,billing/accountchangeorautomaticjobactivation. No new functional source changes made. Task record remains local to avoid publishing unrelated interrupted operational notes.
