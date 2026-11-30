"""Single console sink for everything a GO-Diff run prints.

Every message the run emits goes through a :class:`Reporter`, so the format,
the iteration stamp, and -- critically -- the flushing are decided in one
place instead of at thirty scattered ``print`` calls.

Why the flushing matters
------------------------
Under SLURM, ``#SBATCH --output`` points stdout at a file, which makes Python
give ``sys.stdout`` an 8 KB block buffer while ``stderr``/``logging``/
``warnings`` stay unbuffered.  Two things follow: Lightning's INFO lines
appear *before* the stdout they actually follow, and a job killed by SIGTERM
loses whatever is still sitting in the buffer -- typically the whole final
stage.  A :class:`rich.console.Console` flushes its file on every write, so
routing output through one both fixes go-diff's own durability and, because
the buffer is shared, drags any pending plain ``print`` output (AGeDi's
per-epoch lines, for instance) out with it.
"""

from __future__ import annotations

import sys

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# Stage labels are padded to this width so the event stream columns up.
_STAGE_WIDTH = 9
# Prefixes are padded to this width; "[iter 100]" is exactly this long, so
# three-digit iterations still line up with "[iter 07]".
_PREFIX_WIDTH = 10
# Console width used when stdout is not a TTY.  Rich would otherwise fall
# back to 80 columns, which wraps the iteration panel.
_FILE_WIDTH = 100


class Reporter:
    """Formats and emits GO-Diff's console output.

    Parameters
    ----------
    console : rich.console.Console or None
        Console to write through.  ``None`` (the default) builds one on
        ``sys.stdout``, fixed to :data:`_FILE_WIDTH` columns when stdout is
        not a TTY so redirected output has a stable layout.
    quiet : bool
        Suppress all output.  The formatting methods still return their
        strings, so :meth:`iteration_panel` remains usable for writing
        ``summary.txt`` in a quiet run.
    width : int or None
        Explicit console width, overriding the TTY-based default.  Ignored
        when *console* is given.
    """

    def __init__(
        self,
        console: Console | None = None,
        quiet: bool = False,
        width: int | None = None,
    ) -> None:
        if console is None:
            if width is None and not sys.stdout.isatty():
                width = _FILE_WIDTH
            console = Console(file=sys.stdout, width=width)
        self.console = console
        self.quiet = quiet
        self._iteration: int | None = None

    # ------------------------------------------------------------------
    # Iteration stamping
    # ------------------------------------------------------------------

    def set_iteration(self, iteration: int | None) -> None:
        """Stamp every subsequent line with *iteration*.

        ``None`` reverts to the ``[setup]`` prefix used before the loop
        starts and after it finishes.
        """
        self._iteration = iteration

    def _prefix(self) -> str:
        if self._iteration is None:
            return "[setup]".ljust(_PREFIX_WIDTH)
        return f"[iter {self._iteration:02d}]".ljust(_PREFIX_WIDTH)

    # ------------------------------------------------------------------
    # Emitting
    # ------------------------------------------------------------------

    def _emit(self, text: Text) -> None:
        if self.quiet:
            return
        self.console.print(text)
        # Rich flushes its file itself, but only for the writes it makes.
        # Being explicit keeps the guarantee if the console is swapped for
        # one wrapping a buffered file object.
        flush = getattr(self.console.file, "flush", None)
        if flush is not None:
            flush()

    def event(self, stage: str, message: str, style: str = "cyan") -> None:
        """Emit one aligned, iteration-stamped line.

        Renders as ``[iter 07] sampling  n=1000 batch=256 T=0.412``.  The
        message is emitted as literal text -- square brackets in it are never
        mistaken for rich markup.
        """
        text = Text()
        text.append(self._prefix(), style="dim")
        text.append(" ")
        text.append(stage[:_STAGE_WIDTH].ljust(_STAGE_WIDTH), style=style)
        text.append(" ")
        text.append(message)
        self._emit(text)

    def warn(self, stage: str, message: str) -> None:
        """Emit an event line styled as a warning."""
        self.event(stage, message, style="yellow")

    def rule(self, title: str) -> None:
        """Emit a horizontal rule -- the replacement for the ``=== STAGE i ===`` banner."""
        if self.quiet:
            return
        self.console.rule(Text(title))
        flush = getattr(self.console.file, "flush", None)
        if flush is not None:
            flush()

    # ------------------------------------------------------------------
    # The iteration summary
    # ------------------------------------------------------------------

    @staticmethod
    def format_rows(rows: list[tuple[str, str]]) -> str:
        """Render ``(label, value)`` pairs as a left-aligned block.

        The label column is sized to the longest label, so the values line up
        without any per-call width bookkeeping.
        """
        if not rows:
            return ""
        width = max(len(label) for label, _ in rows)
        return "\n".join(f"{label.ljust(width)}  {value}" for label, value in rows)

    def iteration_panel(self, title: str, rows: list[tuple[str, str]]) -> str:
        """Print the end-of-iteration panel and return its body as plain text.

        The returned string is what gets written to the iteration's
        ``summary.txt``, so the console and the file are formatted once and
        cannot drift apart.
        """
        body = self.format_rows(rows)
        if not self.quiet:
            self.console.print(Panel(Text(body), title=title, title_align="left"))
            flush = getattr(self.console.file, "flush", None)
            if flush is not None:
                flush()
        return body


# Module-level fallback, so a controller used outside a GODiff run still
# prints rather than crashing on a missing reporter.
_default_reporter: Reporter | None = None


def default_reporter() -> Reporter:
    """The process-wide :class:`Reporter` used when none has been injected."""
    global _default_reporter
    if _default_reporter is None:
        _default_reporter = Reporter()
    return _default_reporter
