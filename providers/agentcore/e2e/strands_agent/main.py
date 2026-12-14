"""Strands agent used to generate AgentCore traces for the migration end-to-end test."""
import os

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent, tool
from strands.models import BedrockModel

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


agent = Agent(
    model=BedrockModel(model_id=os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")),
    system_prompt="You are a concise order-support assistant. Use tools when they help.",
    tools=[lookup_order, shipping_cost],
)


@app.entrypoint
def invoke(payload):
    result = agent(payload.get("prompt", "Hello"))
    return {"result": str(result)}


if __name__ == "__main__":
    app.run()
