"""Tests for go_diff.reporter.Reporter: the single console sink every
controller and GODiff.run() route their output through.

Console rendering is checked against an injected rich.console.Console
writing to a StringIO, rather than real stdout, so these tests are
deterministic regardless of terminal width or TTY-ness.
"""

from __future__ import annotations

import io

from rich.console import Console

from go_diff.reporter import Reporter, default_reporter


def _make_reporter(**kwargs) -> tuple[Reporter, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, width=100, no_color=True)
    return Reporter(console=console, **kwargs), buf


class TestEvent:
    def test_event_includes_stage_and_message(self):
        reporter, buf = _make_reporter()
        reporter.event("sampling", "n=16 batch=8 T=0.500")
        out = buf.getvalue()
        assert "sampling" in out
        assert "n=16 batch=8 T=0.500" in out

    def test_before_set_iteration_uses_setup_prefix(self):
        reporter, buf = _make_reporter()
        reporter.event("stage", "message")
        assert "[setup]" in buf.getvalue()

    def test_set_iteration_stamps_the_prefix(self):
        reporter, buf = _make_reporter()
        reporter.set_iteration(7)
        reporter.event("stage", "message")
        assert "[iter 07]" in buf.getvalue()

    def test_set_iteration_none_reverts_to_setup(self):
        reporter, buf = _make_reporter()
        reporter.set_iteration(3)
        reporter.set_iteration(None)
        reporter.event("stage", "message")
        assert "[setup]" in buf.getvalue()

    def test_two_digit_and_three_digit_iterations_both_render(self):
        reporter, buf = _make_reporter()
        reporter.set_iteration(100)
        reporter.event("stage", "message")
        assert "[iter 100]" in buf.getvalue()

    def test_stage_alignment_is_consistent_across_calls(self):
        """Different stage-label lengths should not change where the message starts."""
        reporter, buf = _make_reporter()
        reporter.set_iteration(1)
        reporter.event("a", "first")
        reporter.event("sampling", "second")
        lines = [l for l in buf.getvalue().splitlines() if l.strip()]
        # The prefix + padded stage column is a fixed width, so "first" and
        # "second" should start at the same column in both lines.
        assert lines[0].index("first") == lines[1].index("second")


class TestWarn:
    def test_warn_still_includes_stage_and_message(self):
        reporter, buf = _make_reporter()
        reporter.warn("nan-guard", "training loss is nan")
        out = buf.getvalue()
        assert "nan-guard" in out
        assert "training loss is nan" in out


class TestQuiet:
    def test_quiet_suppresses_event_output(self):
        reporter, buf = _make_reporter(quiet=True)
        reporter.event("stage", "message")
        reporter.warn("stage", "message")
        reporter.rule("title")
        assert buf.getvalue() == ""

    def test_quiet_iteration_panel_returns_text_but_prints_nothing(self):
        reporter, buf = _make_reporter(quiet=True)
        text = reporter.iteration_panel("Iteration 0", [("T", "0.500")])
        assert "0.500" in text
        assert buf.getvalue() == ""


class TestIterationPanel:
    def test_panel_body_contains_every_row(self):
        reporter, buf = _make_reporter()
        rows = [("T", "0.500 -> 0.400"), ("buffer", "16/96")]
        text = reporter.iteration_panel("Iteration 3", rows)
        assert "0.500 -> 0.400" in text
        assert "16/96" in text
        # And the same content reaches the console.
        out = buf.getvalue()
        assert "0.500 -> 0.400" in out
        assert "16/96" in out

    def test_panel_rows_align_on_the_longest_label(self):
        text = Reporter.format_rows([("t", "x"), ("buffer", "y")])
        lines = text.splitlines()
        assert lines[0].index("x") == lines[1].index("y")

    def test_empty_rows_returns_empty_string(self):
        assert Reporter.format_rows([]) == ""


class TestDefaultReporter:
    def test_default_reporter_is_a_singleton(self):
        assert default_reporter() is default_reporter()

    def test_default_reporter_is_a_reporter_instance(self):
        assert isinstance(default_reporter(), Reporter)
