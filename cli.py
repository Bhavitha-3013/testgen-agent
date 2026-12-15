"""TestPilot command line.

    python cli.py examples/practice_repo --target calculator.py:divide
    python cli.py examples/practice_repo --provider scripted   # offline demo, no API key
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harness.env import MissingKeyError, load_env_file, require_key
from harness.agent_loop import DEFAULT_MAX_STEPS, build_task, run_agent
from harness.providers import PROVIDERS, make_provider
from harness.tools import Toolbox
from harness.tracker import Tracker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="testgen", description="Generate unit tests with an LLM agent.")
    parser.add_argument("repo", help="path to the Python repository to test")
    parser.add_argument("--target", help="file or file:function to test, e.g. calculator.py:divide")
    parser.add_argument("--provider", choices=PROVIDERS, default="anthropic")
    parser.add_argument("--model", help="model id (defaults depend on the provider)")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--log-dir", default="runs", help="where to save the JSON run log")
    parser.add_argument("--quiet", action="store_true", help="only print the final result")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)

    # Windows consoles may not be UTF-8: never crash on a character we print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    env_file = load_env_file()
    try:
        require_key(args.provider, env_file)
    except MissingKeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not Path(args.repo).is_dir():
        print(f"Error: repo folder not found: {args.repo}", file=sys.stderr)
        return 2
    toolbox = Toolbox(Path(args.repo))
    provider = make_provider(args.provider, args.model)
    tracker = Tracker(verbose=not args.quiet, color=not args.no_color and sys.stdout.isatty())

    result = run_agent(provider, toolbox, build_task(args.target), args.max_steps, tracker)
    log_path = tracker.save(Path(args.log_dir), result)

    print(f"\nTokens: {tracker.input_tokens} in / {tracker.output_tokens} out   log: {log_path}")
    if result.final_message:
        print(f"\nAgent summary:\n{result.final_message}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
