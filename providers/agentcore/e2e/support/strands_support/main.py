"""Strands support agent for the prod-like AgentCore test: a supervisor with a refund sub-agent,
AgentCore Memory for conversation history and AgentCore Gateway tools behind a Lambda."""
import logging
import os
import uuid

from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig
from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from mcp_proxy_for_aws.client import aws_iam_streamablehttp_client
from strands import Agent, tool
from strands.models import BedrockModel
from strands.tools.mcp import MCPClient

from support_data import CUSTOMERS, ORDERS, refund_eligibility, search_articles

REGION = os.getenv("AWS_REGION", "us-west-2")
MODEL_ID = os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
MEMORY_ID = os.getenv("MEMORY_ID")
GATEWAY_URL = os.getenv("GATEWAY_URL")
log = logging.getLogger("support")
app = BedrockAgentCoreApp()
REFUNDS = {}


@tool
def lookup_customer(customer_id: str) -> dict:
    """Look up a customer's profile, membership tier and their order IDs."""
    if customer_id not in CUSTOMERS:
        raise ValueError(f"Customer {customer_id} not found")
    orders = [o["id"] for o in ORDERS.values() if o["customer_id"] == customer_id]
    return {**CUSTOMERS[customer_id], "order_ids": orders}


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's item, amount, status and carrier."""
    if order_id not in ORDERS:
        raise ValueError(f"Order {order_id} not found")
    return ORDERS[order_id]


@tool
def search_help_center(query: str) -> list:
    """Search help-center articles about returns, refunds, shipping, warranty, sizing and membership."""
    return search_articles(query)


@tool
def escalate_to_human(customer_id: str, summary: str) -> dict:
    """Open a ticket for a human agent when the customer asks for one or the issue can't be resolved."""
    return {"ticket_id": f"T-{uuid.uuid4().hex[:6]}", "queue": "tier2", "customer_id": customer_id}


@tool
def check_refund_eligibility(order_id: str) -> dict:
    """Check whether an order can be refunded under the return policy."""
    return refund_eligibility(order_id)


@tool
def issue_refund(order_id: str, amount: float, reason: str) -> dict:
    """Issue a refund for an eligible order. The amount can't exceed the order total."""
    eligibility = refund_eligibility(order_id)
    if not eligibility["eligible"]:
        raise ValueError(f"Refund rejected: {eligibility['reason']}")
    if amount > eligibility["max_refund"]:
        raise ValueError(f"Refund rejected: {amount} exceeds the order total {eligibility['max_refund']}")
    if order_id in REFUNDS:
        raise ValueError(f"Refund already issued for {order_id}")
    REFUNDS[order_id] = amount
    return {"refund_id": f"R-{uuid.uuid4().hex[:6]}", "order_id": order_id, "amount": amount}


def _model():
    return BedrockModel(model_id=MODEL_ID, region_name=REGION)


@tool
def refund_specialist(request: str) -> str:
    """Hand a refund or return request to the refund specialist. Include the order ID and what the customer wants."""
    specialist = Agent(
        name="refund_specialist",
        model=_model(),
        system_prompt=(
            "You handle refunds. Check eligibility before refunding, never refund more than the order total, "
            "and explain the outcome in one or two sentences."
        ),
        tools=[check_refund_eligibility, issue_refund],
        callback_handler=None,
    )
    return str(specialist(request))


def _gateway_tools():
    if not GATEWAY_URL:
        return []
    client = MCPClient(lambda: aws_iam_streamablehttp_client(GATEWAY_URL, "bedrock-agentcore", REGION))
    try:
        client.start()
        return client.list_tools_sync()
    except Exception:
        log.exception("AgentCore Gateway tools unavailable")
        return []


GATEWAY_TOOLS = _gateway_tools()
SYSTEM_PROMPT = (
    "You are the support assistant for an outdoor gear store. Be concise and friendly. "
    "Look things up with tools rather than guessing, delegate refunds and returns to the refund specialist, "
    "use track_shipment for delivery questions about shipped orders and check_inventory for stock questions, "
    "and escalate to a human when asked or when you can't resolve the issue."
)


@app.entrypoint
def invoke(payload, context):
    customer_id = payload.get("customer_id")
    if not customer_id:
        raise ValueError("customer_id is required")
    session_manager = None
    if MEMORY_ID:
        session_manager = AgentCoreMemorySessionManager(
            AgentCoreMemoryConfig(memory_id=MEMORY_ID, session_id=context.session_id, actor_id=customer_id),
            region_name=REGION,
        )
    agent = Agent(
        name="support_supervisor",
        model=_model(),
        system_prompt=f"{SYSTEM_PROMPT} The signed-in customer is {customer_id}.",
        tools=[lookup_customer, lookup_order, search_help_center, escalate_to_human, refund_specialist, *GATEWAY_TOOLS],
        session_manager=session_manager,
        callback_handler=None,
    )
    return {"result": str(agent(payload.get("prompt", "Hello")))}


if __name__ == "__main__":
    app.run()
