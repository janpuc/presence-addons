"""Staggered unicast ICMPv6 pinger for Matter-over-Thread bulbs.

Strictly avoids multicast pings to prevent reply storms and light-switch lag.
Prefers unprivileged Linux SOCK_DGRAM IPPROTO_ICMPV6 sockets and automatically
falls back to `ping -6` subprocesses when socket permissions deny ICMPv6.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
import struct
import subprocess
import time
from dataclasses import dataclass

from .models import BulbConfig

logger = logging.getLogger(__name__)

ICMPV6_ECHO_REQUEST = 128
ICMPV6_ECHO_REPLY = 129


@dataclass(slots=True)
class PingStats:
    """Per-bulb ping telemetry."""

    sent: int = 0
    succeeded: int = 0
    failed: int = 0
    last_rtt_ms: float | None = None
    last_error: str | None = None


def validate_unicast_ipv6(addr: str) -> ipaddress.IPv6Address:
    """Ensure the target address is a valid unicast IPv6 address (never multicast)."""
    ip = ipaddress.IPv6Address(addr)
    if ip.is_multicast:
        raise ValueError(f"Refusing to ping multicast IPv6 address: {addr}")
    return ip


def check_ipv6_route(prefix: str) -> tuple[bool, str]:
    """Verify whether the host routing table contains the Thread OMR IPv6 prefix."""
    if not prefix:
        return True, "No Thread OMR prefix configured; skipping route check."
    try:
        proc = subprocess.run(
            ["ip", "-6", "route", "show"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except FileNotFoundError:
        return False, "`ip` utility not found; cannot verify Thread IPv6 route."
    except Exception as exc:
        return False, f"Failed to inspect IPv6 routes: {exc}"

    target_net = ipaddress.IPv6Network(prefix, strict=False)
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        first = parts[0]
        if first == "default":
            continue
        try:
            route_net = ipaddress.IPv6Network(first, strict=False)
        except ValueError:
            continue
        if route_net == target_net or target_net.subnet_of(route_net):
            return True, f"Found Thread IPv6 route: {line.strip()}"

    return (
        False,
        f"Thread OMR prefix {prefix} not found in `ip -6 route`. "
        "Ensure LXC sysctls net.ipv6.conf.eth0.accept_ra=2 and "
        "net.ipv6.conf.eth0.accept_ra_rt_info_max_plen=64 are active.",
    )


class StaggeredICMPv6Pinger:
    """Round-robin staggered unicast ICMPv6 pinger."""

    def __init__(
        self,
        bulbs: list[BulbConfig],
        *,
        interval_ms: int = 100,
        payload_bytes: int = 12,
        timeout_s: float = 1.0,
    ) -> None:
        for b in bulbs:
            validate_unicast_ipv6(b.ipv6)
        self.bulbs = bulbs
        self.interval_ms = max(20, interval_ms)
        self.payload_bytes = max(8, min(64, payload_bytes))
        self.timeout_s = max(0.2, timeout_s)

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._seq = 0
        self._use_dgram_socket: bool | None = None
        self._ident = os.getpid() & 0xFFFF
        self.stats: dict[str, PingStats] = {b.ipv6: PingStats() for b in bulbs}

    def _probe_dgram_socket(self) -> bool:
        if self._use_dgram_socket is not None:
            return self._use_dgram_socket
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM, socket.IPPROTO_ICMPV6)
            sock.close()
            self._use_dgram_socket = True
            logger.debug("Using unprivileged SOCK_DGRAM IPPROTO_ICMPV6 backend")
        except OSError as exc:
            self._use_dgram_socket = False
            logger.info("SOCK_DGRAM ICMPv6 unavailable (%s); falling back to `ping -6`", exc)
        return self._use_dgram_socket

    def _ping_once_dgram_sync(self, ipv6: str, seq: int) -> tuple[bool, float | None, str | None]:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM, socket.IPPROTO_ICMPV6)
            sock.settimeout(self.timeout_s)
            payload = struct.pack("!d", time.monotonic()).ljust(self.payload_bytes, b"\x55")
            # Kernel computes ICMPv6 checksum and overwrites ident on SOCK_DGRAM sockets
            pkt = (
                struct.pack("!BBHHH", ICMPV6_ECHO_REQUEST, 0, 0, self._ident, seq & 0xFFFF)
                + payload
            )
            t0 = time.monotonic()
            sock.sendto(pkt, (ipv6, 0))
            while True:
                remaining = self.timeout_s - (time.monotonic() - t0)
                if remaining <= 0:
                    return False, None, "timeout"
                sock.settimeout(remaining)
                data, _addr = sock.recvfrom(256)
                if len(data) >= 8 and data[0] == ICMPV6_ECHO_REPLY:
                    rx_seq = struct.unpack("!H", data[6:8])[0]
                    if rx_seq == (seq & 0xFFFF):
                        rtt_ms = (time.monotonic() - t0) * 1000.0
                        return True, rtt_ms, None
        except TimeoutError:
            return False, None, "timeout"
        except OSError as exc:
            return False, None, str(exc)
        finally:
            if sock is not None:
                sock.close()

    async def _ping_once_subprocess(self, ipv6: str) -> tuple[bool, float | None, str | None]:
        t0 = time.monotonic()
        timeout_int = max(1, int(round(self.timeout_s)))
        try:
            proc = await asyncio.create_subprocess_exec(
                "ping",
                "-6",
                "-c",
                "1",
                "-W",
                str(timeout_int),
                "-s",
                str(self.payload_bytes),
                ipv6,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout_s + 0.5)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                return False, None, "timeout"
            if proc.returncode == 0:
                return True, (time.monotonic() - t0) * 1000.0, None
            err = stderr.decode("utf-8", errors="ignore").strip() or f"exit {proc.returncode}"
            return False, None, err
        except FileNotFoundError:
            return False, None, "`ping` binary not found"
        except Exception as exc:
            return False, None, str(exc)

    async def ping_once(self, ipv6: str) -> bool:
        """Send one unicast ICMPv6 Echo Request without blocking the event loop."""
        validate_unicast_ipv6(ipv6)
        self._seq = (self._seq + 1) & 0xFFFF
        seq = self._seq
        st = self.stats.setdefault(ipv6, PingStats())
        st.sent += 1

        if self._probe_dgram_socket():
            ok, rtt_ms, err = await asyncio.to_thread(self._ping_once_dgram_sync, ipv6, seq)
        else:
            ok, rtt_ms, err = await self._ping_once_subprocess(ipv6)

        if ok:
            st.succeeded += 1
            st.last_rtt_ms = rtt_ms
            st.last_error = None
        else:
            st.failed += 1
            st.last_error = err
        return ok

    async def _run_loop(self) -> None:
        if not self.bulbs:
            return
        interval_s = self.interval_ms / 1000.0
        idx = 0
        in_flight: set[asyncio.Task[bool]] = set()
        try:
            while not self._stop_event.is_set():
                bulb = self.bulbs[idx % len(self.bulbs)]
                idx += 1

                # Fire asynchronously so one unreachable bulb never stalls the stagger cadence
                if len(in_flight) < max(16, len(self.bulbs) * 3):
                    task = asyncio.create_task(self.ping_once(bulb.ipv6))
                    in_flight.add(task)
                    task.add_done_callback(in_flight.discard)

                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval_s)
                except TimeoutError:
                    pass
        finally:
            for t in list(in_flight):
                t.cancel()
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="icmpv6-pinger")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            await self._task
            self._task = None
