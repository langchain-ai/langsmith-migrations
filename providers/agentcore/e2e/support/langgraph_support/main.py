"""LangGraph support agent for the prod-like AgentCore test: a triage node routing to specialist
ReAct subgraphs, AgentCore Memory as the checkpointer and AgentCore Gateway tools behind a Lambda."""
import asyncio
import os
import uuid
from typing import Literal

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, create_react_agent
from opentelemetry.instrumentation.langchain import LangchainInstrumentor
from pydantic import BaseModel

from support_data import CUSTOMERS, ORDERS, refund_eligibility, search_articles

LangchainInstrumentor().instrument()

REGION = os.getenv("AWS_REGION", "us-west-2")
MODEL_ID = os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
MEMORY_ID = os.getenv("MEMORY_ID")
GATEWAY_URL = os.getenv("GATEWAY_URL")
GATEWAY_TARGET = os.getenv("GATEWAY_TARGET", "SupportTools")
app = BedrockAgentCoreApp()
model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
REFUNDS = {}


async def _call_gateway(name: str, arguments: dict) -> str:
    from mcp import ClientSession
    from mcp_proxy_for_aws.client import aws_iam_streamablehttp_client

    async with aws_iam_streamablehttp_client(GATEWAY_URL, "bedrock-agentcore", REGION) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(f"{GATEWAY_TARGET}___{name}", arguments)
    text = "".join(getattr(c, "text", "") for c in result.content)
    if result.is_error:
        raise RuntimeError(text or f"{name} failed")
    return text


@tool
def lookup_customer(customer_id: str) -> dict:
    """Look up a customer's profile, membership tier and their order IDs."""
    if customer_id not in CUSTOMERS:
        raise ValueError(f"Customer {customer_id} not found")
    return {**CUSTOMERS[customer_id], "order_ids": [o["id"] for o in ORDERS.values() if o["customer_id"] == customer_id]}


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's item, amount, status and carrier."""
    if order_id not in ORDERS:
        raise ValueError(f"Order {order_id} not found")
    return ORDERS[order_id]


@tool
def track_shipment(order_id: str, carrier: str) -> str:
    """Get the latest carrier scan and ETA for a shipped order."""
    return asyncio.run(_call_gateway("track_shipment", {"order_id": order_id, "carrier": carrier}))


@tool
def check_inventory(sku: str) -> str:
    """Check whether a product SKU is in stock."""
    return asyncio.run(_call_gateway("check_inventory", {"sku": sku}))


@tool
def search_help_center(query: str) -> list:
    """Search help-center articles about returns, refunds, shipping, warranty, sizing and membership."""
    return search_articles(query)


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


@tool
def escalate_to_human(customer_id: str, summary: str) -> dict:
    """Open a ticket for a human agent when the customer asks for one or the issue can't be resolved."""
    return {"ticket_id": f"T-{uuid.uuid4().hex[:6]}", "queue": "tier2", "customer_id": customer_id}


class Triage(BaseModel):
    """Which specialist should handle the latest customer message."""

    team: Literal["orders", "refunds", "general"]


def _tools(*tools):
    """Tool errors go back to the model as error messages, like Strands does, instead of failing the run."""
    return ToolNode(list(tools), handle_tool_errors=True)


SPECIALISTS = {
    "orders": create_react_agent(
        model, _tools(lookup_customer, lookup_order, track_shipment, check_inventory),
        prompt="You handle order status, delivery and stock questions. Be concise.", name="orders_specialist",
    ),
    "refunds": create_react_agent(
        model, _tools(lookup_customer, lookup_order, check_refund_eligibility, issue_refund, escalate_to_human),
        prompt="You handle refunds and returns. Check eligibility before refunding. Be concise.", name="refunds_specialist",
    ),
    "general": create_react_agent(
        model, _tools(search_help_center, lookup_customer, escalate_to_human),
        prompt="You answer policy and account questions from the help center. Be concise.", name="general_specialist",
    ),
}


class State(MessagesState):
    team: str
    customer_id: str


def triage(state: State) -> dict:
    decision = model.with_structured_output(Triage).invoke([
        SystemMessage(
            "Route the customer's latest message: orders for order status, tracking, delivery and stock; "
            "refunds for refunds, returns and damaged items; general for policies, membership and anything else."
        ),
        *state["messages"][-4:],
    ])
    return {"team": decision.team}


def _specialist(team: str):
    def run(state: State) -> dict:
        context = SystemMessage(f"The signed-in customer is {state['customer_id']}.")
        result = SPECIALISTS[team].invoke({"messages": [context, *state["messages"]]})
        return {"messages": result["messages"][-1:]}
    return run


def _checkpointer():
    if not MEMORY_ID:
        return InMemorySaver()
    from langgraph_checkpoint_aws import AgentCoreMemorySaver

    return AgentCoreMemorySaver(MEMORY_ID, region_name=REGION)


builder = StateGraph(State)
builder.add_node("triage", triage)
for team in SPECIALISTS:
    builder.add_node(team, _specialist(team))
    builder.add_edge(team, END)
builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", lambda s: s["team"], list(SPECIALISTS))
graph = builder.compile(checkpointer=_checkpointer())


@app.entrypoint
def invoke(payload, context):
    customer_id = payload.get("customer_id")
    if not customer_id:
        raise ValueError("customer_id is required")
    config = {"configurable": {"thread_id": context.session_id or "default", "actor_id": customer_id}}
    state = graph.invoke(
        {"messages": [HumanMessage(payload.get("prompt", "Hello"))], "customer_id": customer_id}, config
    )
    return {"result": state["messages"][-1].content, "team": state.get("team")}


if __name__ == "__main__":
    app.run()
