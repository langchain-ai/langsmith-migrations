"""LangGraph agent used to generate AgentCore traces for the migration end-to-end test."""
import os

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from opentelemetry.instrumentation.langchain import LangchainInstrumentor

LangchainInstrumentor().instrument()

ORDERS = {
    "A100": {"status": "shipped", "carrier": "UPS", "eta_days": 2},
    "A200": {"status": "processing", "carrier": None, "eta_days": 5},
}

app = BedrockAgentCoreApp()


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's shipping status by its ID."""
    if order_id not in ORDERS:
        raise ValueError(f"Order {order_id} not found")
    return ORDERS[order_id]


@tool
def shipping_cost(weight_kg: float, express: bool = False) -> float:
    """Compute the shipping cost in USD for a parcel."""
    return round(4.5 + weight_kg * (3.0 if express else 1.2), 2)


graph = create_react_agent(
    ChatBedrockConverse(model=os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")),
    tools=[lookup_order, shipping_cost],
    prompt="You are a concise order-support assistant. Use tools when they help.",
    checkpointer=InMemorySaver(),
)


@app.entrypoint
def invoke(payload, context):
    config = {"configurable": {"thread_id": context.session_id or "default"}}
    state = graph.invoke({"messages": [("user", payload.get("prompt", "Hello"))]}, config)
    return {"result": state["messages"][-1].content}


if __name__ == "__main__":
    app.run()
