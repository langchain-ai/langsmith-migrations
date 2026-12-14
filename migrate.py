AVAILABLE_PROVIDERS = [
    "langfuse",
    "arize-phoenix",
    "mlflow",
    "agentcore",
]

## ------------------------------------------------------------
## Helpers
## ------------------------------------------------------------
def display_config(name: str, resource_name: str):
    from config import INCLUDE_MODEL_IN_PROMPTS, NUM_TRACES_TO_REPLAY
    print("\n")
    print("╭─────────────────────────────────────────────────────────────╮")
    print("│                    MIGRATION SETTINGS                       │")
    print("╰─────────────────────────────────────────────────────────────╯")
    print(f"-  Migrate {name} {resource_name}s")
    print(
        f"-  Include models in prompts: {'+ Yes' if INCLUDE_MODEL_IN_PROMPTS else '- No'}"
        f"\n-  Number of traces to replay: {NUM_TRACES_TO_REPLAY}"
    )
    print("─" * 63)


def capture_user_selection(name: str,resource_name: str):
    # Get user selection
    while True:
        choice = input(
            f"Migrate the {resource_name} associated with your {name} API key? (y/n): "
        ).strip().lower()
            
        if choice == 'no' or choice == 'n':
            print("Migration cancelled.")
            return False
        elif choice == 'yes' or choice == 'y':
            break
        else:
            print("Invalid input. Please enter 'yes or 'no'")
            continue
    return True


## ------------------------------------------------------------
## Main Migration Function
## ------------------------------------------------------------
def migrate(provider: str):
    if provider == "mlflow":
        from providers.mlflow.main import interactive_migration
        return interactive_migration()
    if provider == "langfuse":
        from providers.langfuse.main import migrate_langfuse
        from utils.langfuse import lf_get_projects
        display_config("Langfuse", "project")
        migrate = capture_user_selection("Langfuse", "project")
        projects = lf_get_projects()
        if not migrate:
            return
        if not projects:
            print("No project found for the configured API keys.")
            return
        migrate_langfuse(projects)
    elif provider == "arize-phoenix":
        from providers.phoenix.main import migrate_phoenix
        from utils.phoenix import phoenix_get_projects
        display_config("Arize Phoenix", "project")
        projects = phoenix_get_projects()
        if not projects:
            print("No projects found in Arize Phoenix.")
            return
        migrate = capture_user_selection("Arize Phoenix", "projects")
        if not migrate:
            return
        migrate_phoenix(projects)
    elif provider == "agentcore":
        from config import AGENTCORE_RUNTIMES, AWS_REGION
        from providers.agentcore.main import exit_on_failure, migrate_agentcore
        from utils.agentcore import agentcore_list_runtimes
        display_config("AgentCore", "runtime")
        runtimes = agentcore_list_runtimes()
        if not runtimes:
            print(f"No AgentCore runtime log groups matched in {AWS_REGION}.")
            return
        if not AGENTCORE_RUNTIMES:
            print("AGENTCORE_RUNTIMES is not set, so every runtime endpoint below is included.")
        for runtime in runtimes:
            print(f"   • {runtime['name']}")
        migrate = capture_user_selection("AWS", "AgentCore runtimes")
        if not migrate:
            return
        exit_on_failure(migrate_agentcore(runtimes))
    
    
def prompt_for_provider() -> str:
    print("\nSelect a provider to migrate from:")
    for idx, p in enumerate(AVAILABLE_PROVIDERS, start=1):
        print(f"  {idx}. {p}")
    while True:
        raw = input("\nEnter number or name (q to quit): ").strip().lower()
        if raw == "q":
            return None
        # number selection
        if raw.isdigit():
            i = int(raw)
            if 1 <= i <= len(AVAILABLE_PROVIDERS):
                return AVAILABLE_PROVIDERS[i - 1]
        # name selection
        if raw in AVAILABLE_PROVIDERS:
            return raw
        print("Invalid selection. Please choose a valid number or name from the list.")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Migrate resources to LangSmith")
    parser.add_argument('--provider', choices=AVAILABLE_PROVIDERS)
    args, provider_args = parser.parse_known_args(argv)
    provider = args.provider or prompt_for_provider()
    if not provider:
        print("Migration cancelled.")
        return
    if provider == 'mlflow' and provider_args:
        from providers.mlflow.main import cli
        return cli(provider_args)
    if provider_args:
        parser.error('Additional CLI arguments are supported only for MLflow')
    return migrate(provider)


if __name__ == '__main__':
    main()
