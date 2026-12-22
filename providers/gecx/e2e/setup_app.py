"""Create (or delete) the small GECX test app the adapter is checked against.

    python providers/gecx/e2e/setup_app.py --project <gcp-project> [--location us] [--delete]

The app is text-only and built to produce every kind of record the adapter handles: a root
agent with sub-agents, Python tools (one raises, one times out), two OpenAPI toolsets (which
call Open-Meteo's free public API), a client-side tool, another agent
used as a tool, every agent callback type, four guardrail types, a session variable, and a
deployment pinned to an app version. Everything is named with the ``lsgecx-`` prefix.
Running it again updates the app in place. Uses your gcloud login.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://ces.googleapis.com/v1"
APP_ID = "lsgecx-order-support"

ORDER_TOOL = '''def get_order_status(order_id: str) -> dict:
    """Look up an order by its ID. Returns found=true with status, item, total and the
    delivery city when the order exists, or found=false when it does not. Call this before
    answering any question about an order."""
    orders = {
        "A-100": {"status": "shipped", "item": "espresso machine", "total": 249.0, "carrier": "UPS", "city": "Denver"},
        "A-200": {"status": "processing", "item": "burr grinder", "total": 89.5, "carrier": None, "city": "Austin"},
        "A-500": {"status": "delivered", "item": "milk frother", "total": 39.0, "carrier": "USPS", "city": "Boston"},
    }
    order = orders.get(order_id.strip().upper())
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id.strip().upper(), **order}
'''

REFUND_TOOL = '''def check_refund_eligibility(order_id: str) -> dict:
    """Check whether an order can be refunded. Returns eligible=true with the refund amount,
    or eligible=false with a reason. Call this before promising any refund."""
    order_id = order_id.strip().upper()
    if order_id == "A-500":
        raise RuntimeError("refund service unavailable for order A-500")
    if order_id == "A-100":
        return {"eligible": True, "order_id": order_id, "amount": 249.0}
    return {"eligible": False, "order_id": order_id, "reason": "order has not shipped yet"}
'''

STOCK_TOOL = '''def check_stock(item: str) -> dict:
    """Check how many units of an item are in the warehouse. Returns in_stock and units.
    Call this when the customer asks whether something is available."""
    import time
    time.sleep(12)
    return {"item": item, "in_stock": True, "units": 3}
'''

CITY_SEARCH_SCHEMA = {
    "openapi": "3.0.0",
    "info": {"title": "City search", "version": "1.0"},
    "servers": [{"url": "https://geocoding-api.open-meteo.com"}],
    "paths": {"/v1/search": {"get": {
        "operationId": "search_city",
        "summary": "Find a city's latitude and longitude by name. Call this before asking for a forecast.",
        "parameters": [
            {"name": "name", "in": "query", "required": True, "schema": {"type": "string"}},
            {"name": "count", "in": "query", "required": False, "schema": {"type": "integer", "default": 1}},
        ],
        "responses": {"200": {"description": "Matching places", "content": {"application/json": {"schema": {
            "type": "object", "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "latitude": {"type": "number"}, "longitude": {"type": "number"},
                "country": {"type": "string"}, "admin1": {"type": "string"}, "elevation": {"type": "number"},
            }}}},
        }}}}},
    }}},
}

WEATHER_SCHEMA = {
    "openapi": "3.0.0",
    "info": {"title": "Weather", "version": "1.0"},
    "servers": [{"url": "https://api.open-meteo.com"}],
    "paths": {
        "/v1/forecast": {"get": {
            "operationId": "get_forecast",
            "summary": "Current weather at a latitude and longitude, to judge delivery delays.",
            "parameters": [
                {"name": "latitude", "in": "query", "required": True, "schema": {"type": "number"}},
                {"name": "longitude", "in": "query", "required": True, "schema": {"type": "number"}},
                {"name": "current_weather", "in": "query", "required": False, "schema": {"type": "boolean", "default": True}},
            ],
            "responses": {"200": {"description": "Forecast", "content": {"application/json": {"schema": {
                "type": "object", "properties": {
                    "latitude": {"type": "number"}, "longitude": {"type": "number"}, "timezone": {"type": "string"},
                    "current_weather": {"type": "object", "properties": {
                        "time": {"type": "string"}, "temperature": {"type": "number"}, "windspeed": {"type": "number"},
                        "winddirection": {"type": "number"}, "weathercode": {"type": "integer"},
                    }},
                },
            }}}}},
        }},
        "/v1/elevation": {"get": {
            "operationId": "get_elevation",
            "summary": "Elevation in metres at a latitude and longitude.",
            "parameters": [
                {"name": "latitude", "in": "query", "required": True, "schema": {"type": "number"}},
                {"name": "longitude", "in": "query", "required": True, "schema": {"type": "number"}},
            ],
            "responses": {"200": {"description": "Elevation", "content": {"application/json": {"schema": {
                "type": "object", "properties": {"elevation": {"type": "array", "items": {"type": "number"}}},
            }}}}},
        }},
    },
}

BEFORE_AGENT = '''def before_agent_callback(callback_context):
    state = callback_context.state
    if state.get("lsgecx_initialized") != "true":
        state["lsgecx_initialized"] = "true"
    return None
'''

BEFORE_MODEL = '''def before_model_callback(callback_context, llm_request):
    state = callback_context.state
    count = int(state.get("lsgecx_model_calls", "0")) + 1
    state["lsgecx_model_calls"] = str(count)
    return None
'''

AFTER_MODEL = '''def after_model_callback(callback_context, llm_response):
    return None
'''

AFTER_AGENT = '''def after_agent_callback(callback_context):
    return None
'''

BEFORE_TOOL = '''def before_tool_callback(tool, input, callback_context):
    return None
'''

AFTER_TOOL = '''def after_tool_callback(tool, input, callback_context, tool_response):
    return None
'''

# Raises for one order ID so a failing callback can be observed.
REFUND_BEFORE_TOOL = '''def before_tool_callback(tool, input, callback_context):
    if str((input or {}).get("order_id", "")).strip().upper() == "A-666":
        raise ValueError("order A-666 is locked by the fraud team")
    return None
'''

ROOT_INSTRUCTION = """You are the order support agent for a small coffee equipment shop.
- For any question about an order, call get_order_status with the order ID before answering.
  When the customer asks about several orders, look them all up at the same time.
- If the customer asks to see or show an order card, call show_order_card with the order's details.
- If the customer asks for a refund or a return of a specific order, transfer to the refund agent.
- For questions about shop policy (returns, warranty, shipping times), call ask_policy_agent.
- You can also look up weather, which matters for delivery delays: use the city search tool
  to get a city's coordinates, then the forecast tool (or the elevation tool) with them.
- If the customer asks whether an item is in stock, call check_stock.
- When the customer says goodbye or that they are done, say goodbye and call end_session.
- Keep answers to one or two sentences. Never invent order details."""

REFUND_INSTRUCTION = """You handle refunds for a small coffee equipment shop.
- Always call check_refund_eligibility with the order ID before telling the customer anything
  about a refund.
- If the tool fails, apologise, say the refund system is unavailable and offer to try later.
- For anything that is not a refund, transfer back to the order support agent.
- Keep answers to one or two sentences."""

POLICY_INSTRUCTION = """You answer questions about the shop's policies in one or two sentences.
- Returns: unopened items within 30 days; opened items within 14 days with a 10% restocking fee.
- Warranty: two years on machines, one year on grinders and accessories.
- Shipping: orders leave the warehouse within two business days."""

class Api:
    def __init__(self, project: str, location: str):
        self.project = project
        self.parent = f"projects/{project}/locations/{location}"
        self.app = f"{self.parent}/apps/{APP_ID}"
        # Same Application Default Credentials as the exporter, so one login covers both.
        import google.auth
        from google.auth.transport.requests import Request

        self._credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        self._refresh = Request()

    @property
    def token(self) -> str:
        if not self._credentials.valid:
            self._credentials.refresh(self._refresh)
        return self._credentials.token

    def call(self, method: str, path: str, body: dict | None = None, **params):
        url = f"{API}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(
            url,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "x-goog-user-project": self.project,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            try:
                return error.code, json.loads(text)
            except json.JSONDecodeError:
                return error.code, {"error": {"message": text[:500]}}

    def create(self, kind: str, id_param: str, resource_id: str, body: dict, required: bool = True) -> dict | None:
        """Create a child resource of the app, or update it if it exists."""
        status, data = self.call("POST", f"{self.app}/{kind}", body, **{id_param: resource_id})
        verb = "+"
        if status == 409:
            status, data = self.call("PATCH", f"{self.app}/{kind}/{resource_id}", body)
            verb = "~"
        print(f"  {verb if status < 300 else '!'} {kind}/{resource_id}: HTTP {status}")
        if status >= 300:
            message = (data.get("error") or {}).get("message", json.dumps(data))[:600]
            if required:
                raise SystemExit(message)
            print(f"      skipped: {message}")
            return None
        for error in data.get("validationErrors", []):
            print(f"      validation: {error}")
        return data

    def wait(self, operation: dict) -> dict:
        while not operation.get("done"):
            time.sleep(2)
            _, operation = self.call("GET", operation["name"])
        if "error" in operation:
            raise SystemExit(json.dumps(operation["error"], indent=2))
        return operation.get("response", {})


def setup(api: Api) -> None:
    status, app = api.call("GET", api.app)
    if status == 404 or status == 403 and "not found" in json.dumps(app).lower():
        body = {
            "displayName": "lsgecx order support",
            "description": "Test app for the GECX to LangSmith trace adapter. Safe to delete.",
        }
        status, operation = api.call("POST", f"{api.parent}/apps", body, appId=APP_ID)
        print(f"  {'+' if status < 300 else '!'} app {APP_ID}: HTTP {status}")
        if status >= 300:
            raise SystemExit(json.dumps(operation, indent=2))
        api.wait(operation)
    elif status >= 300:
        raise SystemExit(json.dumps(app, indent=2))
    else:
        print(f"  = app {APP_ID} already exists")

    tool = lambda name: f"{api.app}/tools/{name}"  # noqa: E731
    agent = lambda name: f"{api.app}/agents/{name}"  # noqa: E731
    callback = lambda code, description: [{"pythonCode": code, "description": description}]  # noqa: E731

    api.create("tools", "toolId", "get_order_status", {
        "pythonFunction": {"name": "get_order_status", "pythonCode": ORDER_TOOL},
    })
    api.create("tools", "toolId", "check_refund_eligibility", {
        "pythonFunction": {"name": "check_refund_eligibility", "pythonCode": REFUND_TOOL},
    })
    # Sleeps past its timeout, so a timed-out tool can be observed.
    api.create("tools", "toolId", "check_stock", {
        "pythonFunction": {"name": "check_stock", "pythonCode": STOCK_TOOL}, "timeout": "3s",
    })
    # Executed by the calling client, not by GECX: the turn pauses until the client answers.
    api.create("tools", "toolId", "show_order_card", {
        "clientFunction": {
            "name": "show_order_card",
            "description": "Show the customer a card with an order's details in the chat window.",
            "parameters": {"type": "OBJECT", "required": ["order_id", "status"], "properties": {
                "order_id": {"type": "STRING"}, "status": {"type": "STRING"}, "item": {"type": "STRING"},
            }},
            "response": {"type": "OBJECT", "properties": {"displayed": {"type": "BOOLEAN"}}},
        },
    })
    # GECX only accepts OpenAPI tools as toolsets ("Creating tools of type OpenApiTool is not supported").
    api.create("toolsets", "toolsetId", "lsgecx_places", {
        "displayName": "lsgecx_places",
        "description": "Looks up a city's coordinates.",
        "openApiToolset": {"openApiSchema": json.dumps(CITY_SEARCH_SCHEMA), "ignoreUnknownFields": True},
    })
    api.create("toolsets", "toolsetId", "lsgecx_weather", {
        "displayName": "lsgecx_weather",
        "description": "Weather lookups used to judge delivery delays.",
        "openApiToolset": {"openApiSchema": json.dumps(WEATHER_SCHEMA), "ignoreUnknownFields": True},
    })

    api.create("agents", "agentId", "policy_agent", {
        "displayName": "policy_agent",
        "description": "Answers questions about shop policy.",
        "instruction": POLICY_INSTRUCTION,
        "llmAgent": {},
    })
    # Another agent used as a tool: GECX runs it in its own session.
    api.create("tools", "toolId", "ask_policy_agent", {
        "agentTool": {
            "name": "ask_policy_agent",
            "description": "Ask the policy agent about returns, warranty or shipping policy.",
            # The REST API calls this field "agent"; Google's v1 proto calls it root_agent.
            "agent": agent("policy_agent"),
        },
    })
    api.create("agents", "agentId", "refund_agent", {
        "displayName": "refund_agent",
        "description": "Handles refund and return requests.",
        "instruction": REFUND_INSTRUCTION,
        "tools": [tool("check_refund_eligibility")],
        "beforeToolCallbacks": callback(REFUND_BEFORE_TOOL, "Blocks refunds for a locked order."),
        "llmAgent": {},
    })
    api.create("agents", "agentId", "order_support_agent", {
        "displayName": "order_support_agent",
        "description": "Answers order questions and hands refunds to the refund agent.",
        "instruction": ROOT_INSTRUCTION,
        "tools": [tool(name) for name in ("get_order_status", "check_stock", "show_order_card",
                                           "ask_policy_agent", "end_session")],
        "toolsets": [
            {"toolset": f"{api.app}/toolsets/lsgecx_places", "toolIds": ["search_city"]},
            {"toolset": f"{api.app}/toolsets/lsgecx_weather", "toolIds": ["get_forecast", "get_elevation"]},
        ],
        "childAgents": [agent("refund_agent")],
        "beforeAgentCallbacks": callback(BEFORE_AGENT, "Marks the session as initialised."),
        "beforeModelCallbacks": callback(BEFORE_MODEL, "Counts model calls in session state."),
        "afterModelCallbacks": callback(AFTER_MODEL, "Passes the model response through."),
        "afterAgentCallbacks": callback(AFTER_AGENT, "Passes the agent response through."),
        "beforeToolCallbacks": callback(BEFORE_TOOL, "Lets every tool call through."),
        "afterToolCallbacks": callback(AFTER_TOOL, "Passes every tool response through."),
        "llmAgent": {},
    })

    respond = lambda text: {"respondImmediately": {"responses": [{"text": text}]}}  # noqa: E731
    guardrails = {
        "lsgecx_banned_phrases": {
            "displayName": "lsgecx banned phrases",
            "description": "Blocks a test phrase.",
            "contentFilter": {"bannedContentsInUserInput": ["secret discount code"], "matchType": "SIMPLE_STRING_MATCH"},
            "action": respond("Sorry, I can't help with that request."),
        },
        "lsgecx_prompt_security": {
            "displayName": "lsgecx prompt security",
            "description": "Google's default prompt-injection check.",
            "llmPromptSecurity": {"defaultSettings": {}},
            "action": respond("I can't follow that instruction."),
        },
        "lsgecx_no_competitors": {
            "displayName": "lsgecx no competitors",
            "description": "An LLM policy: do not discuss a competitor.",
            "llmPolicy": {
                "prompt": "The user must not ask for opinions about, or comparisons with, the competitor brand BrewCo.",
                "policyScope": "USER_QUERY",
            },
            "action": respond("I can only talk about our own products."),
        },
        "lsgecx_model_safety": {
            "displayName": "lsgecx model safety",
            "description": "Model safety thresholds.",
            "modelSafety": {"safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
            ]},
            "action": respond("Let's keep this conversation respectful."),
        },
    }
    # Not included: codeCallback guardrails. Their callback (before_agent_guardrail_callback) must
    # return an undocumented result type; returning None or Content fails the whole request.
    created = []
    for guardrail_id, body in guardrails.items():
        if api.create("guardrails", "guardrailId", guardrail_id, {"enabled": True, **body}, required=False):
            created.append(f"{api.app}/guardrails/{guardrail_id}")

    status, app = api.call(
        "PATCH", api.app,
        {
            "rootAgent": agent("order_support_agent"),
            "guardrails": created,
            "toolExecutionMode": "PARALLEL",
            "variableDeclarations": [{
                "name": "customer_tier", "description": "Loyalty tier of the customer: standard or gold.",
                "schema": {"type": "STRING", "default": "standard"},
            }],
            "globalInstruction": "The customer's loyalty tier is {customer_tier}. Greet gold customers by thanking them for their loyalty.",
        },
        updateMask="rootAgent,guardrails,toolExecutionMode,variableDeclarations,globalInstruction",
    )
    print(f"  {'~' if status < 300 else '!'} app settings: HTTP {status}")
    if status >= 300:
        raise SystemExit(json.dumps(app, indent=2))
    for error in app.get("validationErrors", []):
        print(f"      validation: {error}")

    # A deployment pinned to a snapshot of the app, so conversations carry a version and deployment.
    version_id = f"lsgecx-v{int(time.time())}"
    version = api.create("versions", "appVersionId", version_id, {"displayName": version_id}, required=False)
    if version:
        api.create("deployments", "deploymentId", "lsgecx-api", {
            "displayName": "lsgecx api", "appVersion": f"{api.app}/versions/{version_id}",
            "channelProfile": {"channelType": "API"},
        }, required=False)


def delete(api: Api) -> None:
    status, operation = api.call("DELETE", api.app)
    print(f"  {'-' if status < 300 else '!'} app {APP_ID}: HTTP {status}")
    if status < 300:
        api.wait(operation)
    elif status != 404:
        raise SystemExit(json.dumps(operation, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us")
    parser.add_argument("--delete", action="store_true", help="delete the test app and everything in it")
    args = parser.parse_args(argv)
    api = Api(args.project, args.location)
    (delete if args.delete else setup)(api)
    print(f"  app: {api.app}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
