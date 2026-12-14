import sys

from providers.agentcore.data.traces import migrate_traces


def migrate_agentcore(runtimes: list[dict]) -> bool:
    """Replay recent traces of each AgentCore runtime endpoint into LangSmith; False if any trace failed."""
    failed = []
    for runtime in runtimes:
        print(f"\n-  Runtime: {runtime['name']}")
        try:
            result = migrate_traces(runtime)
        except Exception as exc:
            print(f"        ! {type(exc).__name__}: {exc}")
            failed.append(runtime["name"])
            continue
        if result["failed"]:
            failed.append(runtime["name"])
    if failed:
        print(f"\n!  Migration finished with failures in: {', '.join(failed)}")
        return False
    print("\n+  Migration complete.")
    return True


def exit_on_failure(ok: bool) -> None:
    if not ok:
        sys.exit(1)
