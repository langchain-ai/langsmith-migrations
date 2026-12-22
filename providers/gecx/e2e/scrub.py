"""Copy a raw GECX response with the project ID and project number replaced, for use as a fixture.

    python providers/gecx/e2e/scrub.py --project-id <id> --project-number <number> raw.json fixture.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEMO_PROJECT_ID = "demo-project"
DEMO_PROJECT_NUMBER = "123456789012"


def scrub(text: str, project_id: str, project_number: str) -> str:
    return text.replace(project_id, DEMO_PROJECT_ID).replace(project_number, DEMO_PROJECT_NUMBER)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--project-number", required=True)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args(argv)
    text = scrub(Path(args.source).read_text(), args.project_id, args.project_number)
    json.loads(text)  # still valid JSON
    Path(args.destination).parent.mkdir(parents=True, exist_ok=True)
    Path(args.destination).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
