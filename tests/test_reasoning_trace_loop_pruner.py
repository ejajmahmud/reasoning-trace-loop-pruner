"""Unit tests for reasoning_trace_loop_pruner."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from reasoning_trace_loop_pruner import (
    PrunerConfig,
    TracePrunerError,
    prune_reasoning_trace,
    shingle_jaccard,
)
from reasoning_trace_loop_pruner.cli import main


class TestReasoningTraceLoopPruner(unittest.TestCase):
    def test_clean_progressive_trace_is_not_pruned(self) -> None:
        trace = (
            "Parse the quadratic equation x^2 - 5x + 6 = 0. "
            "Factor into (x - 2)(x - 3) = 0. "
            "Therefore the roots are x = 2 and x = 3."
        )
        rep = prune_reasoning_trace(trace)
        self.assertFalse(rep.loop_detected)
        self.assertEqual(rep.tokens_saved, 0)
        self.assertEqual(rep.checkpoint_segment_index, rep.total_segments)

    def test_exact_periodic_loop_triggers_early_exit(self) -> None:
        trace = (
            "Compute 8 * 9 = 72. "
            "Wait, let me double check 8 * 9 equals 72. "
            "Wait, let me double check 8 * 9 equals 72. "
            "Wait, let me double check 8 * 9 equals 72."
        )
        rep = prune_reasoning_trace(trace, PrunerConfig(similarity_threshold=0.55, min_repeat_windows=2))
        self.assertTrue(rep.loop_detected)
        self.assertGreater(rep.tokens_saved, 10)
        self.assertLess(rep.checkpoint_segment_index, rep.total_segments)

    def test_hesitation_paraphrase_loop_detected(self) -> None:
        trace = (
            "Start with total 100 dollars. "
            "Wait, let me double check the total amount of 100 dollars carefully. "
            "Actually, let me double check the total amount of 100 dollars right now. "
            "Wait, let me double check the total amount of 100 dollars carefully."
        )
        rep = prune_reasoning_trace(trace, PrunerConfig(similarity_threshold=0.50, min_repeat_windows=2))
        self.assertTrue(rep.loop_detected)
        self.assertGreaterEqual(len(rep.loop_events), 2)

    def test_shingle_jaccard_range(self) -> None:
        self.assertEqual(shingle_jaccard("a b c d", "a b c d", shingle_size=2), 1.0)
        self.assertEqual(shingle_jaccard("a b c", "x y z", shingle_size=2), 0.0)

    def test_invalid_inputs_raise_error(self) -> None:
        with self.assertRaises(TracePrunerError):
            prune_reasoning_trace("   ")
        with self.assertRaises(TracePrunerError):
            prune_reasoning_trace("ok.", PrunerConfig(similarity_threshold=0.0))

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["--demo", "--json"]), 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["loop_detected"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.json"
            p.write_text(json.dumps({"trace": "Step one yields 4. Step two yields 9."}), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["--input", str(p), "--json"]), 0)
            self.assertFalse(json.loads(buf2.getvalue())["loop_detected"])


if __name__ == "__main__":
    unittest.main()
