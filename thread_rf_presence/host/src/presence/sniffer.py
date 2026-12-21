"""Sniffer sources: USB serial JSONL ingest, multi-node wireless UDP, and simulator."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from .config import resolve_serial_device
from .models import (
    BulbConfig,
    RawFrame,
    SnifferNodeConfig,
    SnifferNodeStatus,
    normalize_hex_addr,
)

logger = logging.getLogger(__name__)


def parse_sniffer_jsonl(
    line: str,
    sniffer_id: str,
    host_ts: float | None = None,
) -> tuple[RawFrame | None, dict[str, Any] | None]:
    """Parse one JSONL line from a XIAO ESP32-C6 sniffer.

    Returns (RawFrame, None) for packet lines, (None, event_dict) for control/status
    events (e.g. {"event":"status",...}), or (None, None) for non-JSON boot/log noise.
    Uses the packet's explicit "id" field when present (firmware v0.3.0+), falling back
    to `sniffer_id` for legacy v0.2.x sniffers.
    """
    text = line.strip()
    if not text or not text.startswith("{"):
        return None, None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, None

    if not isinstance(payload, dict):
        return None, None

    explicit_id = payload.get("id") or payload.get("sniffer_id")
    resolved_id = (
        str(explicit_id).strip().lower()
        if isinstance(explicit_id, str) and explicit_id.strip()
        else sniffer_id
    )

    if "event" in payload:
        return None, payload

    try:
        src = normalize_hex_addr(str(payload["src"]))
        if src is None:
            return None, None
        frame = RawFrame(
            sniffer_id=resolved_id,
            host_ts=time.time() if host_ts is None else host_ts,
            device_ts_us=int(payload["ts"]),
            src=src,
            mode=int(payload["mode"]),
            rssi=int(payload["rssi"]),
            lqi=int(payload.get("lqi", 0)),
            frame_type=int(payload.get("ft", 1)),
        )
        return frame, None
    except (KeyError, TypeError, ValueError):
        return None, None


class SerialSnifferSource:
    """Async USB Serial/JTAG sniffer reader for XIAO ESP32-C6."""

    def __init__(
        self,
        sniffer_id: str,
        device: str = "auto",
        baudrate: int = 115200,
        channel: int = 15,
        antenna: str = "internal",
        queue_size: int = 2048,
    ) -> None:
        self.sniffer_id = sniffer_id
        self.configured_device = device
        self.resolved_device: str | None = None
        self.baudrate = baudrate
        self.channel = channel
        self.antenna = antenna

        self._queue: asyncio.Queue[RawFrame] = asyncio.Queue(maxsize=queue_size)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._serial: Any = None
        self._write_lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.connected: bool = False
        self.dropped_host_frames: int = 0
        self._frames_rx: int = 0
        self._last_seen_ts: float | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.resolved_device = resolve_serial_device(self.configured_device)
        self._stop_event.clear()
        self._open_serial()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"sniffer-{self.sniffer_id}",
            daemon=True,
        )
        self._thread.start()
        await asyncio.sleep(0.1)
        await self.set_channel(self.channel)
        await self.set_antenna(self.antenna)

    def _open_serial(self) -> None:
        import serial

        assert self.resolved_device is not None
        self._serial = serial.Serial(
            port=self.resolved_device,
            baudrate=self.baudrate,
            timeout=0.2,
            write_timeout=0.5,
        )
        self._serial.reset_input_buffer()
        self.connected = True
        logger.info("Opened XIAO C6 sniffer on %s", self.resolved_device)

    def _send_command_sync(self, cmd: str) -> None:
        with self._write_lock:
            if self._serial is not None and self._serial.is_open:
                self._serial.write(f"{cmd.strip()}\n".encode("ascii"))
                self._serial.flush()

    async def set_channel(self, channel: int) -> None:
        if not (11 <= channel <= 26):
            raise ValueError(f"Channel {channel} outside 11-26")
        self.channel = channel
        await asyncio.to_thread(self._send_command_sync, f"CH {channel}")

    async def set_antenna(self, antenna: str) -> None:
        mode = "EXT" if antenna.lower() == "external" else "INT"
        self.antenna = "external" if mode == "EXT" else "internal"
        await asyncio.to_thread(self._send_command_sync, f"ANT {mode}")

    async def request_status(self) -> None:
        await asyncio.to_thread(self._send_command_sync, "STATUS")

    def get_node_statuses(
        self, now: float | None = None, *, online_timeout_s: float = 30.0
    ) -> list[SnifferNodeStatus]:
        now_ts = time.time() if now is None else now
        online = self.connected and (
            self._last_seen_ts is None or (now_ts - self._last_seen_ts) <= online_timeout_s
        )
        return [
            SnifferNodeStatus(
                id=self.sniffer_id,
                zone=self.sniffer_id,
                ip=self.resolved_device,
                last_seen_ts=self._last_seen_ts,
                frames_rx=self._frames_rx,
                channel=self.channel,
                online=online,
            )
        ]

    def _enqueue_frame(self, frame: RawFrame) -> None:
        self._frames_rx += 1
        self._last_seen_ts = frame.host_ts
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            self.dropped_host_frames += 1

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._serial is None or not self._serial.is_open:
                    self.resolved_device = resolve_serial_device(self.configured_device)
                    self._open_serial()
                    self._send_command_sync(f"CH {self.channel}")
                raw_line = self._serial.readline()
                if not raw_line:
                    continue
                decoded = raw_line.decode("utf-8", errors="ignore")
                frame, event = parse_sniffer_jsonl(decoded, self.sniffer_id)
                if event is not None:
                    self.events.append(event)
                    if len(self.events) > 64:
                        self.events.pop(0)
                elif frame is not None and self._loop is not None:
                    self._loop.call_soon_threadsafe(self._enqueue_frame, frame)
            except Exception as exc:
                self.connected = False
                logger.warning("Sniffer serial read error (%s), retrying in 1s", exc)
                try:
                    if self._serial is not None:
                        self._serial.close()
                except Exception:
                    pass
                self._serial = None
                self._stop_event.wait(1.0)

    async def frames(self) -> AsyncIterator[RawFrame]:
        while not self._stop_event.is_set():
            try:
                frame = await asyncio.wait_for(self._queue.get(), timeout=0.25)
            except TimeoutError:
                continue
            yield frame

    async def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 2.0)
            self._thread = None
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        self.connected = False


class _UdpProtocol(asyncio.DatagramProtocol):
    """Asyncio UDP datagram receiver feeding newline-delimited JSONL batches."""

    def __init__(self, source: UdpSnifferSource) -> None:
        self._source = source

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._source._handle_datagram(data, addr)


class UdpSnifferSource:
    """Async multi-node UDP JSONL receiver for wireless XIAO ESP32-C6 sniffers.

    Accepts concurrent batched JSONL datagrams from multiple XIAO ESP32-C6 nodes
    on a single UDP port (5515). Nodes running firmware v0.3.0+ tag every line with
    `"id":"<node>"`; legacy v0.2.x nodes without `"id"` resolve via configured IP map
    or fall back to `sniffer_id` (e.g. `living_room`).
    """

    def __init__(
        self,
        sniffer_id: str,
        bind_host: str = "0.0.0.0",
        port: int = 5515,
        channel: int = 15,
        queue_size: int = 8192,
        sniffer_nodes: list[SnifferNodeConfig] | None = None,
    ) -> None:
        self.sniffer_id = sniffer_id.strip().lower()
        self.bind_host = bind_host
        self.port = port
        self.channel = channel
        self._queue: asyncio.Queue[RawFrame] = asyncio.Queue(maxsize=queue_size)
        self._transport: asyncio.DatagramTransport | None = None
        self._running = False
        self.connected = False
        self.last_peer: tuple[str, int] | None = None
        self.udp_packets: int = 0
        self.dropped_host_frames: int = 0
        self.events: list[dict[str, Any]] = []

        self._ip_to_id: dict[str, str] = {}
        self._nodes: dict[str, SnifferNodeStatus] = {}
        for node in sniffer_nodes or []:
            nid = node.id.strip().lower()
            self._nodes[nid] = SnifferNodeStatus(id=nid, zone=node.zone.strip().lower(), ip=node.ip)
            if node.ip:
                self._ip_to_id[node.ip] = nid
        if self.sniffer_id not in self._nodes:
            self._nodes[self.sniffer_id] = SnifferNodeStatus(
                id=self.sniffer_id,
                zone=self.sniffer_id,
            )

    @property
    def resolved_device(self) -> str:
        online = sum(1 for n in self.get_node_statuses() if n.online)
        return f"udp://{self.bind_host}:{self.port} ({online}/{len(self._nodes)} nodes online)"

    def _ensure_node(self, node_id: str, peer_ip: str | None) -> SnifferNodeStatus:
        nid = node_id.strip().lower()
        st = self._nodes.get(nid)
        if st is None:
            st = SnifferNodeStatus(id=nid, zone=nid, ip=peer_ip)
            self._nodes[nid] = st
        elif peer_ip:
            st.ip = peer_ip
        return st

    def get_node_statuses(
        self, now: float | None = None, *, online_timeout_s: float = 30.0
    ) -> list[SnifferNodeStatus]:
        now_ts = time.time() if now is None else now
        out: list[SnifferNodeStatus] = []
        for st in self._nodes.values():
            online = st.last_seen_ts is not None and (now_ts - st.last_seen_ts) <= online_timeout_s
            out.append(
                SnifferNodeStatus(
                    id=st.id,
                    zone=st.zone,
                    ip=st.ip,
                    last_seen_ts=st.last_seen_ts,
                    frames_rx=st.frames_rx,
                    udp_packets=st.udp_packets,
                    wifi_rssi=st.wifi_rssi,
                    channel=st.channel,
                    dropped=st.dropped,
                    online=online,
                )
            )
        return out

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        transport, _protocol = await loop.create_datagram_endpoint(
            lambda: _UdpProtocol(self),
            local_addr=(self.bind_host, self.port),
        )
        self._transport = transport
        sockname = transport.get_extra_info("sockname")
        if isinstance(sockname, tuple) and len(sockname) >= 2:
            self.port = int(sockname[1])
        self._running = True
        self.connected = True
        logger.info(
            "Listening for wireless XIAO C6 UDP batches on %s:%d", self.bind_host, self.port
        )

    def _handle_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        self.last_peer = addr
        self.udp_packets += 1
        now = time.time()
        peer_ip = addr[0]
        fallback_id = self._ip_to_id.get(peer_ip, self.sniffer_id)
        text = data.decode("utf-8", errors="ignore")
        touched_nodes: set[str] = set()

        for raw_line in text.splitlines():
            frame, event = parse_sniffer_jsonl(raw_line, fallback_id, host_ts=now)
            if event is not None:
                ev_id = str(event.get("id") or fallback_id).strip().lower()
                st = self._ensure_node(ev_id, peer_ip)
                st.last_seen_ts = now
                if "wifi_rssi" in event and event["wifi_rssi"] is not None:
                    st.wifi_rssi = int(event["wifi_rssi"])
                if "ch" in event and event["ch"] is not None:
                    st.channel = int(event["ch"])
                if "dropped" in event and event["dropped"] is not None:
                    st.dropped = int(event["dropped"])
                touched_nodes.add(ev_id)
                self.events.append(event)
                if len(self.events) > 64:
                    self.events.pop(0)
            elif frame is not None:
                st = self._ensure_node(frame.sniffer_id, peer_ip)
                st.last_seen_ts = now
                st.frames_rx += 1
                touched_nodes.add(frame.sniffer_id)
                try:
                    self._queue.put_nowait(frame)
                except asyncio.QueueFull:
                    self.dropped_host_frames += 1

        for nid in touched_nodes:
            self._nodes[nid].udp_packets += 1

    async def set_channel(self, channel: int) -> None:
        self.channel = channel

    async def request_status(self) -> None:
        return None

    async def frames(self) -> AsyncIterator[RawFrame]:
        while self._running:
            try:
                frame = await asyncio.wait_for(self._queue.get(), timeout=0.25)
            except TimeoutError:
                continue
            yield frame

    async def stop(self) -> None:
        self._running = False
        self.connected = False
        if self._transport is not None:
            self._transport.close()
            self._transport = None


class SimulatedSnifferSource:
    """Synthetic sniffer stream for offline UI dry-runs and automated tests."""

    def __init__(
        self,
        sniffer_id: str,
        bulbs: list[BulbConfig],
        *,
        rate_hz_per_bulb: float = 2.0,
        seed: int = 42,
        sniffer_nodes: list[SnifferNodeConfig] | None = None,
    ) -> None:
        self.sniffer_id = sniffer_id
        self.bulbs = bulbs
        self.rate_hz_per_bulb = rate_hz_per_bulb
        self._rng = random.Random(seed)
        self._running = False
        self._start_ts = 0.0
        self.channel = 15
        self.connected = True
        self._sniffer_nodes = sniffer_nodes or [SnifferNodeConfig(id=sniffer_id, zone=sniffer_id)]

    def get_node_statuses(
        self, now: float | None = None, *, online_timeout_s: float = 30.0
    ) -> list[SnifferNodeStatus]:
        _ = online_timeout_s
        now_ts = time.time() if now is None else now
        return [
            SnifferNodeStatus(
                id=n.id,
                zone=n.zone,
                ip="127.0.0.1",
                last_seen_ts=now_ts,
                channel=self.channel,
                wifi_rssi=-55,
                online=self._running,
            )
            for n in self._sniffer_nodes
        ]

    async def start(self) -> None:
        self._running = True
        self._start_ts = time.time()

    async def stop(self) -> None:
        self._running = False

    async def set_channel(self, channel: int) -> None:
        self.channel = channel

    async def frames(self) -> AsyncIterator[RawFrame]:
        base_rssi: dict[str, float] = {}
        for idx, b in enumerate(self.bulbs):
            base_rssi[b.name] = -52.0 - (idx % 6) * 3.0

        spacing = 1.0 / max(1.0, self.rate_hz_per_bulb * max(1, len(self.bulbs)))
        idx = 0
        while self._running:
            bulb = self.bulbs[idx % len(self.bulbs)]
            idx += 1
            now = time.time()
            elapsed = (now - self._start_ts) % 120.0

            rssi = base_rssi[bulb.name] + self._rng.gauss(0.0, 0.5)
            if 30.0 <= elapsed < 45.0 and idx % len(self.bulbs) == 1:
                rssi += self._rng.gauss(0.0, 1.4)
            elif 45.0 <= elapsed < 70.0:
                rssi += math.sin(elapsed * 3.0 + idx) * 4.5 + self._rng.gauss(0.0, 1.8)
            elif 70.0 <= elapsed < 100.0:
                if bulb.role == "standing":
                    rssi -= 5.0
                elif bulb.name == self.bulbs[-1].name:
                    rssi -= 3.2

            src = bulb.rloc16 or f"0x{0x3000 + idx:04x}"
            # Emit from matching zone sniffer if present, else primary sniffer
            sid = next(
                (n.id for n in self._sniffer_nodes if n.zone == bulb.zone),
                self.sniffer_id,
            )
            yield RawFrame(
                sniffer_id=sid,
                host_ts=now,
                device_ts_us=int((now - self._start_ts) * 1_000_000),
                src=src,
                mode=2,
                rssi=int(round(rssi)),
                lqi=240,
                frame_type=1,
            )
            await asyncio.sleep(spacing)
