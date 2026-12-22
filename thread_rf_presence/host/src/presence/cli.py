"""Command-line interface for the Thread Bulb RF Presence Engine."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.live import Live
from rich.table import Table

from .config import load_config, save_config
from .detector import MultiZoneDetector
from .discover import RLOC16Discoverer
from .features import SlidingWindowFeatureExtractor
from .interfaces import SnifferSource
from .models import (
    AppConfig,
    BulbConfig,
    GroundTruthLabel,
    PresenceState,
    RawFrame,
    RayFeatures,
    SnifferNodeConfig,
)
from .pinger import StaggeredICMPv6Pinger, check_ipv6_route
from .recorder import SessionRecorder, analyze_session
from .sniffer import SerialSnifferSource, SimulatedSnifferSource, UdpSnifferSource
from .ui_tui import HOTKEY_LABELS, keyboard_listener, render_dashboard
from .ui_web import WebDashboardHub

app = typer.Typer(
    name="presence",
    help="Thread Bulb RF Presence Engine (Multi-Sniffer Multi-Zone).",
    no_args_is_help=True,
)
console = Console()


def _effective_sniffer_nodes(cfg: AppConfig) -> list[SnifferNodeConfig]:
    if cfg.sniffers:
        return list(cfg.sniffers)
    return [SnifferNodeConfig(id=cfg.sniffer.id, zone=cfg.detector.zone)]


def _make_sniffer(
    cfg: AppConfig,
    *,
    device: str | None,
    channel: int | None,
    simulate: bool,
    udp_port: int | None = None,
) -> SnifferSource:
    nodes = _effective_sniffer_nodes(cfg)
    if simulate:
        return SimulatedSnifferSource(cfg.sniffer.id, cfg.bulbs, sniffer_nodes=nodes)
    if udp_port is not None or (device is None and cfg.sniffer.mode == "udp"):
        return UdpSnifferSource(
            sniffer_id=cfg.sniffer.id,
            bind_host=cfg.sniffer.udp_bind_host,
            port=udp_port if udp_port is not None else cfg.sniffer.udp_port,
            channel=channel or cfg.sniffer.channel,
            sniffer_nodes=nodes,
        )
    return SerialSnifferSource(
        sniffer_id=cfg.sniffer.id,
        device=device or cfg.sniffer.serial_device,
        baudrate=cfg.sniffer.baudrate,
        channel=channel or cfg.sniffer.channel,
        antenna=cfg.sniffer.antenna,
    )


@app.command()
def sniff(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")] = Path(
        "config.yaml"
    ),
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Serial device override")
    ] = None,
    udp_port: Annotated[
        int | None, typer.Option("--udp-port", help="Listen for wireless UDP batches on this port")
    ] = None,
    channel: Annotated[
        int | None, typer.Option("--channel", help="802.15.4 channel (11-26)")
    ] = None,
    count: Annotated[
        int, typer.Option("--count", "-n", help="Stop after N frames (0 = unlimited)")
    ] = 0,
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Use synthetic frame generator")
    ] = False,
) -> None:
    """Stream raw parsed IEEE 802.15.4 frames from the XIAO ESP32-C6 sniffer(s)."""
    cfg = load_config(config)
    sniffer = _make_sniffer(
        cfg, device=device, channel=channel, simulate=simulate, udp_port=udp_port
    )
    bulb_by_rloc = {b.rloc16: b.friendly_name for b in cfg.bulbs if b.rloc16}

    async def _run() -> None:
        await sniffer.start()
        seen = 0
        console.print(f"[bold green]Listening on channel {channel or cfg.sniffer.channel}[/]")
        try:
            async for frame in sniffer.frames():
                seen += 1
                name = bulb_by_rloc.get(frame.src, "-")
                console.print(
                    f"[magenta]{frame.sniffer_id:<12}[/] [dim]{frame.device_ts_us:>12}[/]  "
                    f"src=[cyan]{frame.src:<18}[/] mode={frame.mode} "
                    f"rssi=[bold]{frame.rssi:>4}[/] dBm lqi={frame.lqi:>3} "
                    f"ft={frame.frame_type}  bulb=[yellow]{name}[/]"
                )
                if count > 0 and seen >= count:
                    break
        finally:
            await sniffer.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


@app.command()
def discover(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")] = Path(
        "config.yaml"
    ),
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Serial device override")
    ] = None,
    udp_port: Annotated[
        int | None, typer.Option("--udp-port", help="Listen for wireless UDP batches on this port")
    ] = None,
    burst_s: Annotated[
        float, typer.Option("--burst", help="Ping burst duration per bulb (seconds)")
    ] = 3.5,
    ping_hz: Annotated[
        float, typer.Option("--ping-hz", help="Targeted unicast ping rate per bulb")
    ] = 5.0,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Write discovered RLOC16s back to config.yaml")
    ] = True,
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Dry-run against synthetic frames")
    ] = False,
) -> None:
    """Auto-discover live Thread RLOC16 short addresses for all configured bulbs."""
    cfg = load_config(config)
    if not simulate:
        ok, msg = check_ipv6_route(cfg.thread.omr_prefix)
        style = "green" if ok else "bold yellow"
        console.print(f"[{style}]{msg}[/]")

    sniffer = _make_sniffer(cfg, device=device, channel=None, simulate=simulate, udp_port=udp_port)
    pinger = StaggeredICMPv6Pinger(
        cfg.bulbs,
        interval_ms=cfg.pinger.interval_ms,
        payload_bytes=cfg.pinger.payload_bytes,
        timeout_s=cfg.pinger.timeout_s,
    )

    async def _run() -> None:
        await sniffer.start()
        try:
            discoverer = RLOC16Discoverer(
                sniffer,
                pinger,
                burst_s=burst_s,
                ping_hz=ping_hz,
            )
            console.print(
                f"Discovering {len(cfg.bulbs)} bulbs on channel {cfg.sniffer.channel} "
                f"({burst_s:.1f}s burst @ {ping_hz:.1f} Hz each)"
            )
            results = await discoverer.discover_all(cfg.bulbs)
        finally:
            await sniffer.stop()

        tbl = Table(title="RLOC16 Discovery Results")
        tbl.add_column("Bulb", style="bold")
        tbl.add_column("IPv6", style="dim")
        tbl.add_column("Prev RLOC16")
        tbl.add_column("Discovered", style="bold cyan")
        tbl.add_column("Spike Hz", justify="right")
        tbl.add_column("Med RSSI", justify="right")
        tbl.add_column("Conf", justify="right")
        tbl.add_column("Notes")

        by_name = {b.name: b for b in cfg.bulbs}
        updated = 0
        for r in results:
            if r.discovered_rloc16:
                by_name[r.bulb_name].rloc16 = r.discovered_rloc16
                updated += 1
            tbl.add_row(
                r.bulb_name,
                r.ipv6,
                r.previous_rloc16 or "-",
                r.discovered_rloc16 or "[red]NOT FOUND[/]",
                f"{r.spike_hz:+.1f}",
                "-" if r.median_rssi is None else f"{r.median_rssi:.1f}",
                f"{r.confidence:.2f}",
                r.note,
            )
        console.print(tbl)

        if save and updated > 0:
            save_config(cfg, config)
            console.print(
                f"[bold green]Saved {updated}/{len(cfg.bulbs)} RLOC16 mappings to {config}[/]"
            )
        elif updated == 0:
            console.print("[bold red]No RLOC16 mappings resolved, config not modified.[/]")

    asyncio.run(_run())


@app.command()
def check(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")] = Path(
        "config.yaml"
    ),
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Serial device override")
    ] = None,
    udp_port: Annotated[
        int | None, typer.Option("--udp-port", help="Listen for wireless UDP batches on this port")
    ] = None,
    skip_serial: Annotated[
        bool, typer.Option("--skip-serial", help="Only check Thread IPv6 route and bulb pings")
    ] = False,
) -> None:
    """Preflight check: Thread IPv6 route, unicast bulb pings, and XIAO C6 stream."""
    cfg = load_config(config)

    route_ok, route_msg = check_ipv6_route(cfg.thread.omr_prefix)
    console.print(f"[{'green' if route_ok else 'bold red'}]Route:[/] {route_msg}")

    pinger = StaggeredICMPv6Pinger(
        cfg.bulbs,
        interval_ms=cfg.pinger.interval_ms,
        payload_bytes=cfg.pinger.payload_bytes,
        timeout_s=cfg.pinger.timeout_s,
    )

    async def _run_checks() -> bool:
        all_ok = route_ok
        tbl = Table(title="Configured Bulb Unicast IPv6 Reachability")
        tbl.add_column("Zone")
        tbl.add_column("Bulb", style="bold")
        tbl.add_column("Role")
        tbl.add_column("IPv6", style="dim")
        tbl.add_column("RLOC16", style="cyan")
        tbl.add_column("Ping")
        tbl.add_column("RTT", justify="right")

        for bulb in cfg.bulbs:
            ok = await pinger.ping_once(bulb.ipv6)
            st = pinger.stats[bulb.ipv6]
            if not ok:
                all_ok = False
            rtt = "-" if st.last_rtt_ms is None else f"{st.last_rtt_ms:.1f} ms"
            status = "[green]OK[/]" if ok else f"[red]FAIL ({st.last_error})[/]"
            tbl.add_row(
                bulb.zone,
                bulb.friendly_name,
                bulb.role,
                bulb.ipv6,
                bulb.rloc16 or "-",
                status,
                rtt,
            )
            await asyncio.sleep(0.08)
        console.print(tbl)

        if skip_serial:
            return all_ok

        sniffer = _make_sniffer(cfg, device=device, channel=None, simulate=False, udp_port=udp_port)
        try:
            await sniffer.start()
            if hasattr(sniffer, "request_status"):
                await sniffer.request_status()
            rx_count = 0

            async def _sample_rx() -> None:
                nonlocal rx_count
                async for _frame in sniffer.frames():
                    rx_count += 1
                    if rx_count >= 3:
                        return

            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(_sample_rx(), timeout=3.0)
            events = getattr(sniffer, "events", [])
            status_ev = next(
                (ev for ev in reversed(events) if ev.get("event") == "status"),
                None,
            )
            console.print(
                f"[green]Sniffer:[/] {getattr(sniffer, 'resolved_device', cfg.sniffer.id)} "
                f"(status={status_ev}, rx_sample={rx_count} frames in 3.0s)"
            )
            if rx_count == 0:
                all_ok = False
                console.print(
                    "[bold yellow]Warning:[/] 0 frames captured in 3.0s. "
                    "Verify Thread channel and XIAO C6 antenna switch."
                )
        except Exception as exc:
            all_ok = False
            console.print(f"[bold red]Sniffer:[/] {exc}")
        finally:
            await sniffer.stop()

        return all_ok

    ok = asyncio.run(_run_checks())
    if not ok:
        raise typer.Exit(code=1)


class _QueueSnifferAdapter:
    """Feeds frames tapped from the live ingest loop into RLOC16Discoverer."""

    def __init__(self, sniffer_id: str, queue: asyncio.Queue[RawFrame]) -> None:
        self.sniffer_id = sniffer_id
        self._queue = queue

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def set_channel(self, channel: int) -> None:
        _ = channel

    async def frames(self) -> AsyncIterator[RawFrame]:
        while True:
            yield await self._queue.get()


async def _run_engine(
    *,
    cfg: AppConfig,
    config_path: Path,
    device: str | None,
    udp_port: int | None,
    simulate: bool,
    web: bool,
    host: str,
    port: int,
    auto_record: bool,
    initial_label: GroundTruthLabel,
) -> None:
    if not simulate:
        ok, msg = check_ipv6_route(cfg.thread.omr_prefix)
        if not ok:
            console.print(f"[bold yellow]Warning:[/] {msg}")

    nodes = _effective_sniffer_nodes(cfg)
    sniffer_zones = {n.id: n.zone for n in nodes}

    sniffer = _make_sniffer(cfg, device=device, channel=None, simulate=simulate, udp_port=udp_port)
    pinger = (
        None
        if simulate
        else StaggeredICMPv6Pinger(
            cfg.bulbs,
            interval_ms=cfg.pinger.interval_ms,
            payload_bytes=cfg.pinger.payload_bytes,
            timeout_s=cfg.pinger.timeout_s,
        )
    )
    extractor = SlidingWindowFeatureExtractor(
        cfg.sniffer.id, cfg.bulbs, cfg.detector, sniffers=nodes
    )
    multi_detector = MultiZoneDetector(cfg.bulbs, sniffer_zones, cfg.detector)
    recorder = SessionRecorder(cfg.recording.output_dir, cfg)

    current_label: GroundTruthLabel = initial_label
    if auto_record or cfg.recording.auto_record:
        recorder.start(label=current_label)

    stop_event = asyncio.Event()

    def set_label(label: GroundTruthLabel) -> None:
        nonlocal current_label
        current_label = label
        if recorder.active:
            recorder.set_label(label)

    def toggle_record() -> None:
        if recorder.active:
            recorder.stop()
        else:
            recorder.start(label=current_label)

    def reset_baseline(zone: str | None = None) -> None:
        extractor.reset_baselines(zone=zone)
        multi_detector.reset(zone=zone)

    def handle_key(ch: str) -> None:
        if ch in HOTKEY_LABELS:
            set_label(HOTKEY_LABELS[ch])
        elif ch == "r":
            toggle_record()
        elif ch == "b":
            reset_baseline()
        elif ch == "q":
            stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    await sniffer.start()
    if pinger is not None:
        await pinger.start()

    latest_features: list[RayFeatures] = []
    latest_zone_states: dict[str, PresenceState] = {}
    discovery_queue: asyncio.Queue[RawFrame] | None = None
    discovery_task: asyncio.Task[None] | None = None
    status_message = ""

    async def _run_live_discovery(only_unmapped: bool = False) -> None:
        nonlocal discovery_queue, status_message
        if pinger is None:
            status_message = "Discovery requires live hardware (disabled in --simulate mode)."
            return
        targets = [b for b in cfg.bulbs if not b.rloc16] if only_unmapped else list(cfg.bulbs)
        if not targets:
            status_message = "All configured bulbs already have RLOC16 addresses."
            return
        status_message = f"Discovering RLOC16 for {len(targets)} bulbs (~{len(targets) * 4}s)"
        discovery_queue = asyncio.Queue(maxsize=2048)

        def _on_progress(idx: int, total: int, bulb: BulbConfig) -> None:
            nonlocal status_message
            status_message = f"Discovering {idx}/{total}: {bulb.friendly_name}"

        try:
            await pinger.stop()
            adapter = _QueueSnifferAdapter(cfg.sniffer.id, discovery_queue)
            discoverer = RLOC16Discoverer(adapter, pinger)
            exclude = {b.rloc16 for b in cfg.bulbs if b.rloc16} if only_unmapped else None
            results = await discoverer.discover_all(
                targets,
                exclude_rlocs=exclude,
                on_progress=_on_progress,
            )
            by_name = {b.name: b for b in cfg.bulbs}
            mapped = 0
            for r in results:
                if r.discovered_rloc16:
                    by_name[r.bulb_name].rloc16 = r.discovered_rloc16
                    mapped += 1
            extractor.rebuild_index()
            if mapped > 0:
                save_config(cfg, config_path)
            status_message = f"Discovery finished: mapped {mapped}/{len(targets)} bulbs."
        except Exception as exc:
            status_message = f"Discovery failed: {exc}"
        finally:
            discovery_queue = None
            await pinger.start()

    def trigger_discover(only_unmapped: bool = False) -> None:
        nonlocal discovery_task
        if discovery_task is not None and not discovery_task.done():
            return
        discovery_task = asyncio.create_task(
            _run_live_discovery(only_unmapped=only_unmapped), name="live-discover"
        )

    async def ingest_loop() -> None:
        async for frame in sniffer.frames():
            if stop_event.is_set():
                break
            if frame.sniffer_id not in sniffer_zones:
                sniffer_zones[frame.sniffer_id] = frame.sniffer_id
                multi_detector.register_sniffer_zone(frame.sniffer_id, frame.sniffer_id)
            extractor.ingest(frame)
            if discovery_queue is not None:
                with contextlib.suppress(asyncio.QueueFull):
                    discovery_queue.put_nowait(frame)
            if recorder.active:
                recorder.write_frame(frame, extractor.resolve_bulb_name(frame))

    tasks: list[asyncio.Task[None]] = [asyncio.create_task(ingest_loop(), name="ingest")]

    if web:
        import uvicorn

        hub = WebDashboardHub(
            on_label=set_label,
            on_toggle_record=toggle_record,
            on_reset_baseline=reset_baseline,
            on_discover=trigger_discover,
            get_bulb_rlocs=lambda: [
                {
                    "name": b.name,
                    "friendly_name": b.friendly_name,
                    "zone": b.zone,
                    "rloc16": b.rloc16,
                    "ipv6": b.ipv6,
                }
                for b in cfg.bulbs
            ],
            recordings_dir=cfg.recording.output_dir,
        )
        uv_config = uvicorn.Config(hub.app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(uv_config)
        tasks.append(asyncio.create_task(server.serve(), name="web"))
        console.print(f"[bold green]Web diagnostic dashboard listening on http://{host}:{port}[/]")

        try:
            while not stop_event.is_set():
                now = time.time()
                recorder.maybe_rotate(now)
                latest_features = extractor.snapshot(
                    now,
                    room_quiet=multi_detector.room_quiet_map(),
                    stale_zones=multi_detector.stale_static_map(),
                )
                latest_zone_states = multi_detector.evaluate(latest_features, now)
                primary_state = latest_zone_states.get(cfg.detector.zone) or next(
                    iter(latest_zone_states.values())
                )
                if recorder.active:
                    recorder.write_multi_zone_features(
                        latest_features, latest_zone_states, default_state=primary_state
                    )
                node_statuses = (
                    sniffer.get_node_statuses(now) if hasattr(sniffer, "get_node_statuses") else []
                )
                sniffer_label = (
                    "simulated"
                    if simulate
                    else (getattr(sniffer, "resolved_device", None) or cfg.sniffer.serial_device)
                )
                zone_ray_keys = {
                    z: [f.ray_key for f in multi_detector.features_for_zone(latest_features, z)]
                    for z in multi_detector.zones
                }
                await hub.broadcast(
                    channel=cfg.sniffer.channel,
                    sniffer_label=sniffer_label,
                    state=primary_state,
                    zone_states=latest_zone_states,
                    zone_ray_keys=zone_ray_keys,
                    sniffer_nodes=node_statuses,
                    features=latest_features,
                    label=current_label,
                    recording=recorder.active,
                    recording_started_at=recorder.started_at,
                    recording_path=str(recorder.session_dir) if recorder.session_dir else None,
                    total_frames=extractor.total_frames,
                    unknown_rlocs=extractor.unknown_rlocs,
                    discovering=discovery_task is not None and not discovery_task.done(),
                    status_message=status_message,
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=1.0)
        finally:
            server.should_exit = True
    else:
        tasks.append(asyncio.create_task(keyboard_listener(handle_key, stop_event), name="keys"))
        with Live(console=console, refresh_per_second=2, screen=False) as live:
            while not stop_event.is_set():
                now = time.time()
                latest_features = extractor.snapshot(
                    now,
                    room_quiet=multi_detector.room_quiet_map(),
                    stale_zones=multi_detector.stale_static_map(),
                )
                latest_zone_states = multi_detector.evaluate(latest_features, now)
                primary_state = latest_zone_states.get(cfg.detector.zone) or next(
                    iter(latest_zone_states.values())
                )
                if recorder.active:
                    recorder.write_multi_zone_features(
                        latest_features, latest_zone_states, default_state=primary_state
                    )
                sniffer_label = (
                    "simulated"
                    if simulate
                    else (getattr(sniffer, "resolved_device", None) or cfg.sniffer.serial_device)
                )
                primary_feats = multi_detector.features_for_zone(
                    latest_features, primary_state.zone
                )
                live.update(
                    render_dashboard(
                        channel=cfg.sniffer.channel,
                        sniffer_label=sniffer_label,
                        state=primary_state,
                        features=primary_feats,
                        current_label=current_label,
                        recording=recorder.active,
                        recording_path=str(recorder.session_dir) if recorder.session_dir else None,
                        total_frames=extractor.total_frames,
                        unknown_rlocs=extractor.unknown_rlocs,
                    )
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=1.0)

    stop_event.set()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if pinger is not None:
        await pinger.stop()
    await sniffer.stop()
    if recorder.active:
        saved = recorder.session_dir
        recorder.stop()
        console.print(f"[bold green]Saved recording session to {saved}[/]")


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")] = Path(
        "config.yaml"
    ),
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Serial device override")
    ] = None,
    udp_port: Annotated[
        int | None, typer.Option("--udp-port", help="Listen for wireless UDP batches on this port")
    ] = None,
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Run offline with synthetic RF stream")
    ] = False,
    web: Annotated[
        bool, typer.Option("--web", help="Launch FastAPI + WebSocket web UI instead of Rich TUI")
    ] = False,
    host: Annotated[str, typer.Option("--host", help="Web UI bind host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", help="Web UI bind port")] = 8080,
) -> None:
    """Run the live pinger, sniffer(s), feature extractor, multi-zone detector, and dashboard."""
    cfg = load_config(config)
    asyncio.run(
        _run_engine(
            cfg=cfg,
            config_path=config,
            device=device,
            udp_port=udp_port,
            simulate=simulate,
            web=web,
            host=host,
            port=port,
            auto_record=False,
            initial_label="unlabeled",
        )
    )


@app.command()
def record(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to config.yaml")] = Path(
        "config.yaml"
    ),
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Serial device override")
    ] = None,
    udp_port: Annotated[
        int | None, typer.Option("--udp-port", help="Listen for wireless UDP batches on this port")
    ] = None,
    label: Annotated[
        str, typer.Option("--label", "-l", help="Initial ground-truth label")
    ] = "empty",
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Run offline with synthetic RF stream")
    ] = False,
    web: Annotated[
        bool, typer.Option("--web", help="Launch FastAPI + WebSocket web UI instead of Rich TUI")
    ] = False,
    host: Annotated[str, typer.Option("--host", help="Web UI bind host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", help="Web UI bind port")] = 8080,
) -> None:
    """Run the engine with feasibility recording immediately active."""
    cfg = load_config(config)
    asyncio.run(
        _run_engine(
            cfg=cfg,
            config_path=config,
            device=device,
            udp_port=udp_port,
            simulate=simulate,
            web=web,
            host=host,
            port=port,
            auto_record=True,
            initial_label=label,  # type: ignore[arg-type]
        )
    )


@app.command()
def analyze(
    session_dir: Annotated[
        Path, typer.Argument(help="Recorded session directory containing features_1s.csv")
    ],
    zone: Annotated[str | None, typer.Option("--zone", "-z", help="Optional zone filter")] = None,
) -> None:
    """Print per-label RF feasibility statistics for a recorded session."""
    summary = analyze_session(session_dir, zone=zone)
    console.print(f"[bold]Session Analysis:[/] {summary['session_dir']}")

    for label, ldata in summary["labels"].items():
        tbl = Table(
            title=(
                f"Label: {label}  |  {ldata['seconds']}s  |  "
                f"Occupied: {ldata['occupied_pct']:.1f}%  |  Mean Score: {ldata['mean_score']:.2f}"
            )
        )
        tbl.add_column("Ray / Bulb", style="bold")
        tbl.add_column("Role")
        tbl.add_column("Med RSSI", justify="right")
        tbl.add_column("Mean 3s Std", justify="right")
        tbl.add_column("P95 3s Std", justify="right")
        tbl.add_column("Mean |Delta|", justify="right")
        tbl.add_column("Max |Delta|", justify="right")
        tbl.add_column("Rate Hz", justify="right")

        for bulb_name, b in ldata["bulbs"].items():
            tbl.add_row(
                bulb_name,
                str(b["role"]),
                "-" if b["median_rssi"] is None else f"{b['median_rssi']:.1f}",
                f"{b['mean_std_3s']:.2f}",
                f"{b['p95_std_3s']:.2f}",
                "-" if b["mean_abs_delta"] is None else f"{b['mean_abs_delta']:.2f}",
                "-" if b["max_abs_delta"] is None else f"{b['max_abs_delta']:.2f}",
                f"{b['mean_rate_hz']:.2f}",
            )
        console.print(tbl)


if __name__ == "__main__":
    app()
