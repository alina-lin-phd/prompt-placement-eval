"""Rich live dual-pane progress display for concurrent model runs.

Left panel = OpenAI models, right panel = Anthropic models.
Thread-safe: start / update_detail / finish can be called from any thread.
Falls back gracefully if rich is not installed (callers check _RICH_AVAILABLE).
"""
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Generator

try:
    from rich.console import Console, RenderableType
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False


class _Status(Enum):
    QUEUED  = "queued"
    RUNNING = "running"
    DONE    = "done"
    ERROR   = "error"


_ICON: dict = {
    _Status.QUEUED:  ("·", "dim"),
    _Status.RUNNING: ("⟳", "yellow bold"),
    _Status.DONE:    ("✓", "green"),
    _Status.ERROR:   ("✗", "red"),
}


@dataclass
class _Row:
    model_id: str
    reasoning: str
    status: _Status = _Status.QUEUED
    detail: str = ""
    elapsed: float = 0.0
    _start: float = field(default=0.0, repr=False)


def model_key(model_config: dict) -> str:
    """Unique display key for a model config — same id can appear with different reasoning levels."""
    reasoning = model_config.get("reasoning") or model_config.get("thinking", "none")
    return f"{model_config['id']}:{reasoning}"


class DualPaneProgress:
    """Thread-safe dual-pane live display. Left = OpenAI, right = Anthropic."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, _Row] = {}
        self._order: dict[str, list[str]] = {"openai": [], "anthropic": []}
        self._live: "Live | None" = None

    def register(self, model_config: dict) -> None:
        key = model_key(model_config)
        model_id = model_config["id"]
        provider = model_config.get("provider", "")
        reasoning = model_config.get("reasoning") or model_config.get("thinking", "none")
        with self._lock:
            self._rows[key] = _Row(model_id=model_id, reasoning=reasoning)
            bucket = provider if provider in self._order else "anthropic"
            self._order[bucket].append(key)

    def start(self, key: str) -> None:
        with self._lock:
            if key in self._rows:
                r = self._rows[key]
                r.status = _Status.RUNNING
                r._start = time.monotonic()
        self._refresh()

    def update_detail(self, key: str, detail: str) -> None:
        with self._lock:
            if key in self._rows:
                self._rows[key].detail = detail
        self._refresh()

    def finish(self, key: str, error: str | None = None) -> None:
        with self._lock:
            if key in self._rows:
                r = self._rows[key]
                r.elapsed = time.monotonic() - r._start
                r.status = _Status.ERROR if error else _Status.DONE
                r.detail = (error or "")[:64]
        self._refresh()

    def _panel(self, provider: str, title: str) -> "Panel":
        t = Table(show_header=False, box=None, padding=(0, 1), expand=True)
        t.add_column("icon",   width=2,  no_wrap=True)
        t.add_column("model",  ratio=3,  overflow="fold")
        t.add_column("detail", ratio=2,  style="dim", overflow="fold")
        t.add_column("time",   width=6,  justify="right", style="dim")

        for mid in self._order.get(provider, []):
            r = self._rows[mid]
            icon_ch, icon_st = _ICON[r.status]
            label = f"{r.model_id} [dim](r={r.reasoning})[/dim]"
            if r.status == _Status.DONE:
                elapsed_str = f"{r.elapsed:.0f}s"
            elif r.status == _Status.RUNNING:
                elapsed_str = f"{time.monotonic() - r._start:.0f}s"
            else:
                elapsed_str = ""
            t.add_row(
                Text(icon_ch, style=icon_st),
                Text.from_markup(label),
                r.detail,
                elapsed_str,
            )

        return Panel(t, title=f"[bold]{title}[/bold]", border_style="blue", expand=True)

    def _render(self) -> "RenderableType":
        active = [
            (p, title)
            for p, title in [("openai", "OpenAI"), ("anthropic", "Anthropic")]
            if self._order.get(p)
        ]
        if not active:
            return Text("(no models registered)")
        if len(active) == 1:
            p, title = active[0]
            return self._panel(p, title)
        # Use a Table to force side-by-side layout regardless of terminal width.
        layout = Table(box=None, show_header=False, padding=0, expand=True)
        layout.add_column("left",  ratio=1)
        layout.add_column("right", ratio=1)
        layout.add_row(self._panel("openai", "OpenAI"), self._panel("anthropic", "Anthropic"))
        return layout

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    @contextmanager
    def live(self) -> Generator["DualPaneProgress", None, None]:
        console = Console()
        with Live(self._render(), console=console, refresh_per_second=4) as live:
            self._live = live
            try:
                yield self
            finally:
                self._live = None
