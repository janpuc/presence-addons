"""Sequential RLOC16 auto-discovery mapper for Thread bulbs.

Pings one configured bulb IPv6 exclusively at ~5 Hz for 3-5 seconds and watches
the passive 802.15.4 sniffer stream for the short RLOC16 whose packet rate spikes
cleanly above the background rate.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from collections import Counter, defaultdict

from .interfaces import Pinger, SnifferSource
from .models import BulbConfig, DiscoveryResult, RawFrame


async def _collect_frames_for(
    sniffer: SnifferSource,
    duration_s: float,
    *,
    burst_task: asyncio.Task[None] | None = None,
) -> list[RawFrame]:
    collected: list[RawFrame] = []
    deadline = time.monotonic() + duration_s
    stream = sniffer.frames()
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                frame = await asyncio.wait_for(stream.__anext__(), timeout=min(0.2, remaining))
            except TimeoutError:
                continue
            except StopAsyncIteration:
                break
            collected.append(frame)
    finally:
        if burst_task is not None and not burst_task.done():
            burst_task.cancel()
            try:
                await burst_task
            except asyncio.CancelledError:
                pass
    return collected


class RLOC16Discoverer:
    """Maps configured bulb IPv6 addresses to their live Thread RLOC16 short addresses."""

    def __init__(
        self,
        sniffer: SnifferSource,
        pinger: Pinger,
        *,
        baseline_s: float = 1.5,
        burst_s: float = 4.0,
        ping_hz: float = 5.0,
        min_spike_hz: float = 1.5,
        min_burst_frames: int = 4,
    ) -> None:
        self.sniffer = sniffer
        self.pinger = pinger
        self.baseline_s = baseline_s
        self.burst_s = burst_s
        self.ping_hz = ping_hz
        self.min_spike_hz = min_spike_hz
        self.min_burst_frames = min_burst_frames
        self.observed_rlocs: Counter[str] = Counter()

    async def _ping_burst(self, ipv6: str) -> None:
        interval = 1.0 / max(1.0, self.ping_hz)
        while True:
            asyncio.create_task(self.pinger.ping_once(ipv6))
            await asyncio.sleep(interval)

    async def discover_all(
        self,
        bulbs: list[BulbConfig],
        *,
        settle_s: float = 0.5,
    ) -> list[DiscoveryResult]:
        """Discover RLOC16 mappings for every bulb sequentially."""
        bg_frames = await _collect_frames_for(self.sniffer, self.baseline_s)
        bg_counts: Counter[str] = Counter()
        for f in bg_frames:
            if f.mode == 2:
                bg_counts[f.src] += 1
                self.observed_rlocs[f.src] += 1

        bg_rates = {src: count / max(0.1, self.baseline_s) for src, count in bg_counts.items()}

        results: list[DiscoveryResult] = []
        claimed_rlocs: dict[str, str] = {}

        for bulb in bulbs:
            if settle_s > 0:
                await asyncio.sleep(settle_s)

            burst_task = asyncio.create_task(self._ping_burst(bulb.ipv6))
            frames = await _collect_frames_for(
                self.sniffer,
                self.burst_s,
                burst_task=burst_task,
            )

            short_counts: Counter[str] = Counter()
            rssi_by_src: dict[str, list[int]] = defaultdict(list)
            for f in frames:
                if f.mode == 2:
                    short_counts[f.src] += 1
                    rssi_by_src[f.src].append(f.rssi)
                    self.observed_rlocs[f.src] += 1

            candidates: list[tuple[float, str, int, float, float]] = []
            for src, cnt in short_counts.items():
                burst_rate = cnt / max(0.1, self.burst_s)
                bg_rate = bg_rates.get(src, 0.0)
                spike = burst_rate - bg_rate
                candidates.append((spike, src, cnt, bg_rate, burst_rate))

            candidates.sort(key=lambda item: (item[0], item[2]), reverse=True)

            if (
                not candidates
                or candidates[0][0] < self.min_spike_hz
                or candidates[0][2] < self.min_burst_frames
            ):
                results.append(
                    DiscoveryResult(
                        bulb_name=bulb.name,
                        ipv6=bulb.ipv6,
                        previous_rloc16=bulb.rloc16,
                        discovered_rloc16=None,
                        burst_frames=candidates[0][2] if candidates else 0,
                        background_rate_hz=round(candidates[0][3], 2) if candidates else 0.0,
                        burst_rate_hz=round(candidates[0][4], 2) if candidates else 0.0,
                        spike_hz=round(candidates[0][0], 2) if candidates else 0.0,
                        median_rssi=None,
                        confidence=0.0,
                        note="No RLOC16 spiked cleanly above background; check IPv6 reachability.",
                    )
                )
                continue

            top_spike, top_src, top_cnt, top_bg, top_burst = candidates[0]
            second_spike = max(0.0, candidates[1][0]) if len(candidates) > 1 else 0.0
            confidence = round(top_spike / max(1e-6, top_spike + second_spike), 3)
            med_rssi = float(statistics.median(rssi_by_src[top_src]))

            note = ""
            if top_src in claimed_rlocs:
                # If the top spiker is already claimed (e.g. a shared parent router relay),
                # check if the second candidate is a clean unclaimed child RLOC16.
                if (
                    len(candidates) > 1
                    and candidates[1][1] not in claimed_rlocs
                    and candidates[1][0] >= self.min_spike_hz
                    and candidates[1][2] >= self.min_burst_frames
                ):
                    top_spike, top_src, top_cnt, top_bg, top_burst = candidates[1]
                    med_rssi = float(statistics.median(rssi_by_src[top_src]))
                    note = "Skipped shared relay RLOC16; selected direct child RLOC16."
                else:
                    note = (
                        f"Warning: {top_src} also spiked for {claimed_rlocs[top_src]} "
                        "(possible shared Thread router relay)."
                    )

            claimed_rlocs.setdefault(top_src, bulb.name)
            results.append(
                DiscoveryResult(
                    bulb_name=bulb.name,
                    ipv6=bulb.ipv6,
                    previous_rloc16=bulb.rloc16,
                    discovered_rloc16=top_src,
                    burst_frames=top_cnt,
                    background_rate_hz=round(top_bg, 2),
                    burst_rate_hz=round(top_burst, 2),
                    spike_hz=round(top_spike, 2),
                    median_rssi=med_rssi,
                    confidence=confidence,
                    note=note,
                )
            )

        return results
