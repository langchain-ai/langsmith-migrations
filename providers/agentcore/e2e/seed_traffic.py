"""Invoke the test AgentCore runtimes with scripted multi-turn sessions to generate traces."""
import argparse
import json
import sys
import uuid

import boto3

SESSIONS = [
    ["Where is order A100?", "How much would it cost to ship 3 kg express?"],
    ["What's the status of order Z999?"],
    ["Hi! What can you help me with?", "Check order A200.", "And the standard shipping cost for 1.5 kg?"],
    ["Compare express vs standard shipping for a 10 kg parcel."],
    ["Is order A100 shipped yet, and which carrier?", "Thanks, give me a one-line summary."],
    ["Look up orders A100 and A200 and tell me which arrives first."],
]


def invoke(client, runtime_arn: str, session_id: str, prompt: str) -> str:
    response = client.invoke_agent_runtime(
        agentRuntimeArn=runtime_arn,
        runtimeSessionId=session_id,
        payload=json.dumps({"prompt": prompt}).encode(),
    )
    return response["response"].read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_arns", nargs="+")
    parser.add_argument("--region", default="us-west-2")
    args = parser.parse_args()
    client = boto3.client("bedrock-agentcore", region_name=args.region)
    ok = errors = 0
    for arn in args.runtime_arns:
        for turns in SESSIONS:
            session_id = f"lsmig-{uuid.uuid4()}"
            for prompt in turns:
                try:
                    out = invoke(client, arn, session_id, prompt)
                    print(f"{arn.rsplit('/', 1)[-1]} {session_id[:14]} ok: {out[:80]}")
                    ok += 1
                except Exception as exc:
                    print(f"{arn.rsplit('/', 1)[-1]} {session_id[:14]} error: {exc}")
                    errors += 1
    print(f"{ok} invocation(s) succeeded, {errors} failed")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
