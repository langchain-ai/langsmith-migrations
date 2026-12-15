import os
from dotenv import load_dotenv

load_dotenv()

# Langfuse configuration
LF_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LF_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LF_BASE = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Arize Phoenix configuration
PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
PHOENIX_HOST = os.getenv("PHOENIX_HOST", "https://app.phoenix.arize.com")
PHOENIX_SPACE = os.getenv("PHOENIX_SPACE", "")  

# LangSmith configuration
LS_API_KEY = os.getenv("LANGSMITH_API_KEY")
LS_ORG_ID = os.getenv("LANGSMITH_ORGANIZATION_ID")
LS_BASE = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LS_WORKSPACE_ID = os.getenv("LANGSMITH_WORKSPACE_ID")  # Optional: skip workspace creation
LS_AGENT_ID = os.getenv("LANGSMITH_AGENT_ID")
LS_AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "production")

LF_HEADERS = {
    "Content-Type": "application/json",
}

LS_HEADERS = {
    "Content-Type": "application/json",
    "X-API-Key": LS_API_KEY,
    "X-Organization-Id": LS_ORG_ID,
}

# Migration settings
INCLUDE_MODEL_IN_PROMPTS = (
    os.getenv("INCLUDE_MODEL_IN_PROMPTS", "true").lower() == "true"
)
NUM_TRACES_TO_REPLAY = (
    int(os.getenv("NUM_TRACES_TO_REPLAY", "0"))
)

# AgentCore: AWS credentials come from the standard AWS credential chain.
AWS_REGION = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-west-2"
AGENTCORE_LOOKBACK_HOURS = int(os.getenv("AGENTCORE_LOOKBACK_HOURS", "24"))
AGENTCORE_START_TIME = os.getenv("AGENTCORE_START_TIME")
AGENTCORE_END_TIME = os.getenv("AGENTCORE_END_TIME")
AGENTCORE_RUNTIMES = [r.strip() for r in os.getenv("AGENTCORE_RUNTIMES", "").split(",") if r.strip()]

# MLflow: authenticate outside the notebook/CLI; no source setup is required.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks")
MLFLOW_EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID")
MLFLOW_MIGRATION_OUTPUT = os.getenv("MLFLOW_MIGRATION_OUTPUT", "migration-export")
MLFLOW_MIGRATION_PREFIX = os.getenv("MLFLOW_MIGRATION_PREFIX", "mlflow-migration")
