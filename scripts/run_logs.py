"""Print state and task logs of a Databricks job run (development utility).

uv run python scripts/run_logs.py <run_id>
uv run python scripts/run_logs.py --latest      # most recent run in the workspace
"""

from __future__ import annotations

import argparse
import os
import sys

from databricks.sdk import WorkspaceClient


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_id", nargs="?", type=int)
    p.add_argument("--latest", action="store_true")
    p.add_argument("--tail", type=int, default=4000)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    w = WorkspaceClient(profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "dev"))
    run_id = a.run_id or next(iter(w.jobs.list_runs(limit=1))).run_id
    run = w.jobs.get_run(run_id)
    print(f"run {run_id}: {run.run_name} {run.state.life_cycle_state} {run.state.result_state}")
    for task in run.tasks or []:
        out = w.jobs.get_run_output(task.run_id)
        print(f"--- task {task.task_key} ({task.state.result_state}) ---")
        if out.logs:
            print(out.logs[-a.tail :])
        if out.error:
            print("ERROR:", out.error)
        if out.error_trace:
            print(out.error_trace[-a.tail :])


if __name__ == "__main__":
    main()
