"""Rich terminal dashboard with one-keystroke ground-truth labeling."""

from __future__ import annotations

import asyncio
import select
import sys
import termios
import tty
from collections.abc import Callable
from typing import Any

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .models import GroundTruthLabel, PresenceState, RayFeatures

SPARK_CHARS = "▁▂▃▄▅▆▇█"

HOTKEY_LABELS: dict[str, GroundTruthLabel] = {
    "0": "unlabeled",
    "1": "empty",
    "2": "empty_with_bunnies",
    "3": "walking",
    "4": "sitting",
    "5": "bunny_near_sniffer",
}


def sparkline(values: list[float], width: int = 20) -> str:
    if not values:
        return "-" * min(width, 8)
    tail = values[-width:]
    lo = min(tail)
    hi = max(tail)
    span = max(2.0, hi - lo)
    out = []
    for v in tail:
        idx = int(round((v - lo) / span * (len(SPARK_CHARS) - 1)))
        idx = max(0, min(len(SPARK_CHARS) - 1, idx))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def render_dashboard(
    *,
    channel: int,
    sniffer_label: str,
    state: PresenceState | None,
    features: list[RayFeatures],
    current_label: GroundTruthLabel,
    recording: bool,
    recording_path: str | None,
    total_frames: int,
    unknown_rlocs: dict[str, dict[str, float | int]],
) -> Group:
    """Build the Rich renderable for the live terminal dashboard."""
    if state is None:
        occ_badge = Text("WARMING UP", style="bold yellow")
        score_str = "0.00"
        quiet_str = "0s"
        base_str = "seeding"
    elif state.occupied:
        occ_badge = Text(f"OCCUPIED ({state.state.upper()})", style="bold black on green")
        score_str = f"{state.score:.2f}"
        quiet_str = f"{state.quiet_seconds:.0f}s"
        base_str = "FROZEN" if state.baseline_frozen else "UPDATING"
    else:
        occ_badge = Text("EMPTY", style="bold white on blue")
        score_str = f"{state.score:.2f}"
        quiet_str = f"{state.quiet_seconds:.0f}s"
        base_str = "FROZEN" if state.baseline_frozen else "ADAPTING"

    rec_text = (
        f"[bold red]● REC[/] ({recording_path})"
        if recording
        else "[dim]○ IDLE (press r to record)[/]"
    )

    header = Text()
    header.append("Zone: ")
    header.append(state.zone if state else "living_room", style="bold cyan")
    header.append("   Status: ")
    header.append_text(occ_badge)
    header.append(f"   Score: {score_str}   Quiet: {quiet_str}   Baseline: {base_str}\n")
    header.append(f"Sniffer: {sniffer_label} (ch {channel})   Frames: {total_frames}   ")
    header.append("Label: ")
    header.append(current_label, style="bold magenta")

    header_panel = Panel(
        Group(header, Text.from_markup(rec_text)),
        title="Thread Bulb RF Presence Engine (Phase 1 Living Room)",
        border_style="bright_blue",
    )

    def _build_table(title: str, rows: list[RayFeatures], border: str) -> Panel:
        tbl = Table(expand=True, box=None, pad_edge=False)
        tbl.add_column("Bulb", style="bold", ratio=3)
        tbl.add_column("RLOC16", style="cyan", width=8)
        tbl.add_column("RSSI", justify="right", width=6)
        tbl.add_column("1s Med", justify="right", width=8)
        tbl.add_column("3s Std", justify="right", width=8)
        tbl.add_column("Base", justify="right", width=8)
        tbl.add_column("Delta", justify="right", width=8)
        tbl.add_column("Hz", justify="right", width=6)
        tbl.add_column("Trend (30s)", width=22)

        for f in rows:
            rssi_s = "-" if f.last_rssi is None else f"{f.last_rssi}"
            med_s = "-" if f.median_rssi_1s is None else f"{f.median_rssi_1s:.1f}"
            std_style = "bold red" if f.std_rssi_3s >= 1.8 else "white"
            std_s = f"[{std_style}]{f.std_rssi_3s:.2f}[/]"
            base_s = "-" if f.baseline_ema is None else f"{f.baseline_ema:.1f}"
            if f.baseline_delta is None:
                delta_s = "-"
            else:
                d_style = "bold yellow" if abs(f.baseline_delta) >= 2.5 else "green"
                delta_s = f"[{d_style}]{f.baseline_delta:+.1f}[/]"
            rate_s = f"{f.packet_rate_hz:.1f}"
            tbl.add_row(
                f.friendly_name,
                f.rloc16 or "unmapped",
                rssi_s,
                med_s,
                std_s,
                base_s,
                delta_s,
                rate_s,
                sparkline(f.recent_medians),
            )
        return Panel(tbl, title=title, border_style=border)

    standing = [f for f in features if f.role == "standing"]
    ceiling = [f for f in features if f.role != "standing"]

    standing_panel = _build_table(
        "Standing Lamp (Horizontal Torso-Height Ray)",
        standing,
        "yellow",
    )
    ceiling_panel = _build_table(
        "Ceiling Bulbs (4x Diagonal Overhead Rays)",
        ceiling,
        "cyan",
    )

    unknown_top = sorted(
        unknown_rlocs.items(),
        key=lambda kv: int(kv[1].get("count", 0)),
        reverse=True,
    )[:5]
    unknown_str = (
        ", ".join(
            f"{src}({int(info['count'])}@{int(info['last_rssi'])}dBm)" for src, info in unknown_top
        )
        if unknown_top
        else "none"
    )

    footer = Panel(
        Text.from_markup(
            "[bold]Hotkeys:[/] [cyan]1[/]=empty  [cyan]2[/]=empty_with_bunnies  "
            "[cyan]3[/]=walking  [cyan]4[/]=sitting  [cyan]5[/]=bunny_near_sniffer  "
            "[cyan]0[/]=unlabeled  |  [green]r[/]=rec toggle  "
            "[yellow]b[/]=reset baseline  [red]q[/]=quit\n"
            f"[dim]Unmapped RLOC16s (relays/other Thread nodes): {unknown_str}[/]"
        ),
        border_style="dim",
    )

    return Group(header_panel, standing_panel, ceiling_panel, footer)


async def keyboard_listener(
    on_key: Callable[[str], None],
    stop_event: asyncio.Event,
) -> None:
    """Non-blocking single-keystroke listener for TTY stdin."""
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    old_attrs: list[Any] = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            ready, _, _ = await asyncio.to_thread(select.select, [fd], [], [], 0.1)
            if ready:
                ch = sys.stdin.read(1)
                if ch:
                    on_key(ch.lower())
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def create_console() -> Console:
    return Console()
