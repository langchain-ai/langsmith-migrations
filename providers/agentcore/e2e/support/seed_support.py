"""Drive the prod-like support agents with concurrent, multi-turn synthetic customer sessions.

Sessions are generated deterministically from --seed: order lookups, delivery tracking through the
Gateway, stock checks, refunds (eligible, ineligible, duplicate, over-limit), policy questions,
escalations, unknown IDs and a few invocations without a customer ID, which the agents reject
with an error. Throttled and failed (HTTP 500) invocations are retried with backoff, as a
production client would, so each rejected turn produces several failed traces. Each invocation carries a
fresh W3C trace ID, and the trace IDs are written to --manifest so the migration can be verified
against exactly this traffic.
"""
import argparse
import json
import random
import secrets
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).parent / "common"))
from support_data import CUSTOMERS, ORDERS  # noqa: E402

RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "InternalServerException", "RuntimeClientError"}


def _orders_for(customer_id):
    return [o for o in ORDERS.values() if o["customer_id"] == customer_id]


def build_sessions(rng: random.Random, count: int) -> list[dict]:
    sessions = []
    customers = list(CUSTOMERS)
    for _ in range(count):
        cid = rng.choice(customers)
        orders = _orders_for(cid)
        order = rng.choice(orders)
        shipped = next((o for o in orders if o["status"] == "shipped"), order)
        delivered = next((o for o in orders if o["status"] == "delivered"), order)
        kind = rng.choices(
            ["delivery", "refund", "policy", "stock", "mixed", "escalation", "unknown"],
            weights=[22, 26, 14, 10, 16, 7, 5],
        )[0]
        turns = {
            "delivery": [
                "Hi, where is my order?",
                f"It's {shipped['id']}.",
                "Can you check the latest tracking scan?",
                "When should it arrive?",
                "Thanks!",
            ],
            "refund": [
                f"I want to return {delivered['id']}, it didn't fit.",
                "Am I still inside the return window?",
                f"Please refund the full ${delivered['amount']:.2f}.",
                f"Actually, can you refund {delivered['id']} again? I was charged twice.",
                "How long until the money shows up?",
            ],
            "policy": [
                "What's your return policy?",
                "Do members get anything extra?",
                "How much is express shipping?",
                "Do the running shoes run small?",
            ],
            "stock": [
                f"Is the {order['item'].lower()} ({order['sku']}) in stock?",
                "What about SKU-300?",
                "Which of those could ship fastest?",
            ],
            "mixed": [
                "Can you pull up my account?",
                "What's the status of each of my orders?",
                f"For {order['id']}, can I get a refund of ${order['amount'] + 50:.2f}?",
                "OK, what's the most I can get back?",
                "Then track my shipped order if I have one.",
                "And is the ultralight tent in stock?",
                "Summarize what we covered.",
            ],
            "escalation": [
                f"My order {order['id']} arrived damaged.",
                "I don't want a bot, please get me a human.",
                "What's my ticket number?",
            ],
            "unknown": [
                "Where is order O99999?",
                "Maybe it's under customer C9999?",
                "Never mind, check my latest order then.",
            ],
        }[kind]
        n = min(len(turns), rng.randint(2, len(turns)))
        session = {"kind": kind, "customer_id": cid, "turns": turns[:n]}
        if rng.random() < 0.04:
            session["drop_customer_turn"] = rng.randrange(n)
        sessions.append(session)
    return sessions


class Runner:
    def __init__(self, region: str, manifest: Path, max_attempts: int):
        self.client = boto3.client(
            "bedrock-agentcore", region_name=region,
            config=Config(read_timeout=180, retries={"mode": "standard", "max_attempts": 1}, max_pool_connections=32),
        )
        self.manifest = manifest
        self.max_attempts = max_attempts
        self.lock = threading.Lock()
        self.stats = {"invocations": 0, "succeeded": 0, "failed": 0, "retried": 0}

    def _record(self, entry: dict):
        with self.lock:
            self.stats["invocations"] += 1
            self.stats["succeeded" if entry["ok"] else "failed"] += 1
            self.stats["retried"] += entry["attempt"] > 1
            with self.manifest.open("a") as f:
                f.write(json.dumps(entry) + "\n")

    def invoke(self, arn: str, session_id: str, payload: dict, label: str) -> bool:
        for attempt in range(1, self.max_attempts + 1):
            trace_id = secrets.token_hex(16)
            started = time.time()
            entry = {"runtime": arn.rsplit("/", 1)[-1], "session_id": session_id, "trace_id": trace_id,
                     "attempt": attempt, "label": label, "started": started}
            try:
                response = self.client.invoke_agent_runtime(
                    agentRuntimeArn=arn, runtimeSessionId=session_id,
                    traceParent=f"00-{trace_id}-{secrets.token_hex(8)}-01",
                    payload=json.dumps(payload).encode(),
                )
                body = response["response"].read().decode()
                self._record({**entry, "ok": True, "seconds": round(time.time() - started, 2), "output": body[:200]})
                return True
            except ClientError as exc:
                code = exc.response["Error"]["Code"]
                self._record({**entry, "ok": False, "seconds": round(time.time() - started, 2), "error": f"{code}: {exc}"[:300]})
                if code not in RETRYABLE:
                    return False
            except Exception as exc:
                self._record({**entry, "ok": False, "seconds": round(time.time() - started, 2), "error": repr(exc)[:300]})
            time.sleep(min(20, 2 ** attempt) + random.random())
        return False

    def run_session(self, arn: str, session: dict):
        session_id = f"lsmig-support-{uuid.uuid4()}"
        for i, prompt in enumerate(session["turns"]):
            payload = {"prompt": prompt}
            if session.get("drop_customer_turn") != i:
                payload["customer_id"] = session["customer_id"]
            self.invoke(arn, session_id, payload, f"{session['kind']}:{i}")
            time.sleep(random.uniform(0.5, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runtime_arns", nargs="+")
    parser.add_argument("--sessions", type=int, default=40, help="sessions per runtime")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL file of invocations and their trace IDs")
    parser.add_argument("--region", default="us-west-2")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    runner = Runner(args.region, args.manifest, args.max_attempts)
    jobs = [(arn, s) for arn in args.runtime_arns for s in build_sessions(rng, args.sessions)]
    with ThreadPoolExecutor(args.concurrency) as pool:
        for future in [pool.submit(runner.run_session, arn, s) for arn, s in jobs]:
            future.result()
    print(json.dumps(runner.stats))
    if not runner.stats["succeeded"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
