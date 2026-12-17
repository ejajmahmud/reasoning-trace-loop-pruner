"""CLI entrypoint for reasoning-trace-loop-pruner."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .core import PrunerConfig, TracePrunerError, prune_reasoning_trace


def _demo_trace() -> str:
    return (
        "Let x = 7 and y = 11, so x * y = 77. "
        "Now add 13 to get 90. "
        "Wait, let me double check whether 7 * 11 is 77 and 77 + 13 is 90. "
        "Actually, hold on, let me verify again if 7 * 11 is 77 and 77 + 13 is 90. "
        "Wait, let me double check whether 7 * 11 is 77 and 77 + 13 is 90. "
        "Actually, hold on, let me verify again if 7 * 11 is 77 and 77 + 13 is 90."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reasoning-trace-loop-pruner",
        description="Detect CoT backtracking/hesitation loops and prune at early-exit checkpoints.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in looping CoT demo.")
    parser.add_argument("--input", type=str, help="Path to text or JSON file with trace field.")
    parser.add_argument("--threshold", type=float, default=0.58, help="Shingle similarity threshold.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    if args.input:
        raw = Path(args.input).read_text(encoding="utf-8")
        if args.input.lower().endswith(".json"):
            trace = json.loads(raw)["trace"]
        else:
            trace = raw
    else:
        trace = _demo_trace()

    try:
        report = prune_reasoning_trace(trace, PrunerConfig(similarity_threshold=args.threshold))
    except (TracePrunerError, KeyError, TypeError) as exc:
        print(f"Trace pruner error: {exc}")
        return 2

    if args.as_json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(
            f"Loop detected={report.loop_detected} | Checkpoint={report.checkpoint_segment_index}/{report.total_segments} "
            f"| Tokens saved={report.tokens_saved} ({report.savings_ratio:.1%})"
        )
        print(f"Pruned trace: {report.pruned_trace}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
