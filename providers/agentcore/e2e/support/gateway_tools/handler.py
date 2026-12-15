"""Lambda behind the AgentCore Gateway: carrier tracking and inventory tools for the support agents."""
import json
import random


def handler(event, context):
    tool = context.client_context.custom["bedrockAgentCoreToolName"].split("___")[-1]
    if tool == "track_shipment":
        if random.random() < 0.15:
            raise TimeoutError("Carrier tracking API timed out")
        carrier = event.get("carrier", "UPS")
        return {"carrier": carrier, "order_id": event.get("order_id"), "last_scan": random.choice(
            ["Departed regional hub", "Out for delivery", "Arrived at local facility", "Delivered to front door"]
        ), "eta_days": random.randint(0, 4)}
    if tool == "check_inventory":
        return {"sku": event.get("sku"), "in_stock": random.choice([True, True, False]), "warehouse": random.choice(["RNO", "ATL", "PHL"])}
    raise ValueError(f"Unknown tool {tool}: {json.dumps(event)[:200]}")
