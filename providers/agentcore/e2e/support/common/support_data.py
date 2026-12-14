"""Synthetic support data shared by the support agents: customers, orders, help articles, refunds."""
import random

_rng = random.Random(7)
FIRST = ["Ava", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hiro", "Isla", "Jon", "Kai", "Lena", "Mateo", "Nora", "Omar", "Priya"]
LAST = ["Nguyen", "Smith", "Okafor", "Garcia", "Kim", "Rossi", "Patel", "Novak", "Silva", "Cohen"]
PRODUCTS = {
    "SKU-100": ("Trail running shoes", 129.0),
    "SKU-200": ("Insulated water bottle", 34.0),
    "SKU-300": ("Ultralight tent", 389.0),
    "SKU-400": ("Merino base layer", 89.0),
    "SKU-500": ("Headlamp", 49.0),
    "SKU-600": ("Trekking poles", 119.0),
}
STATUSES = ["processing", "shipped", "delivered", "delivered", "delivered", "cancelled", "returned"]
CARRIERS = ["UPS", "FedEx", "USPS", "DHL"]

CUSTOMERS = {}
ORDERS = {}
for i in range(40):
    cid = f"C{1000 + i}"
    CUSTOMERS[cid] = {
        "id": cid,
        "name": f"{_rng.choice(FIRST)} {_rng.choice(LAST)}",
        "tier": _rng.choice(["standard", "standard", "plus", "pro"]),
        "lifetime_orders": _rng.randint(1, 30),
    }
    for _ in range(_rng.randint(1, 4)):
        oid = f"O{50000 + len(ORDERS)}"
        sku = _rng.choice(list(PRODUCTS))
        status = _rng.choice(STATUSES)
        ORDERS[oid] = {
            "id": oid,
            "customer_id": cid,
            "sku": sku,
            "item": PRODUCTS[sku][0],
            "amount": PRODUCTS[sku][1] * _rng.randint(1, 2),
            "status": status,
            "carrier": _rng.choice(CARRIERS) if status in ("shipped", "delivered") else None,
            "days_since_order": _rng.randint(1, 75),
        }

ARTICLES = [
    ("returns", "Returns are accepted within 30 days of delivery for unused items. Pro members get 60 days."),
    ("refunds", "Refunds go back to the original payment method within 5-7 business days after approval."),
    ("shipping", "Standard shipping takes 3-7 business days. Express takes 1-2 business days and costs $15."),
    ("international", "We ship to 40 countries. Duties are collected at checkout for EU and UK orders."),
    ("warranty", "Tents and trekking poles carry a 2-year warranty against manufacturing defects."),
    ("sizing", "Running shoes run half a size small; we recommend ordering half a size up."),
    ("price match", "We match prices from authorized retailers within 14 days of purchase."),
    ("membership", "Plus members get free standard shipping. Pro members also get extended returns and priority support."),
]


def search_articles(query: str, limit: int = 2) -> list[dict]:
    words = {w.strip("?.,!").lower() for w in query.split()}
    scored = sorted(ARTICLES, key=lambda a: -len(words & set((a[0] + " " + a[1]).lower().split())))
    return [{"topic": t, "text": text} for t, text in scored[:limit]]


def refund_eligibility(order_id: str) -> dict:
    order = ORDERS.get(order_id)
    if order is None:
        raise ValueError(f"Order {order_id} not found")
    window = 60 if CUSTOMERS[order["customer_id"]]["tier"] == "pro" else 30
    if order["status"] in ("cancelled", "returned"):
        return {"eligible": False, "reason": f"order is already {order['status']}"}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": "order has not been delivered yet; cancel instead"}
    if order["days_since_order"] > window:
        return {"eligible": False, "reason": f"outside the {window}-day return window"}
    return {"eligible": True, "max_refund": order["amount"]}
