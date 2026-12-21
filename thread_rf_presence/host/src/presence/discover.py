"""Sequential RLOC16 auto-discovery mapper for Thread bulbs across 1 or more sniffers.

Pings one configured bulb IPv6 exclusively at ~5 Hz for 3-4 seconds and watches
all passive 802.15.4 sniffers for the short RLOC16 whose packet rate spikes
cleanly above background on its strongest-hearing sniffer.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable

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
        burst_s: float = 3.5,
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
        settle_s: float = 0.4,
        on_progress: Callable[[int, int, BulbConfig], None] | None = None,
    ) -> list[DiscoveryResult]:
        """Discover RLOC16 mappings for every bulb sequentially."""
        bg_frames = await _collect_frames_for(self.sniffer, self.baseline_s)
        # Track background rate per (sniffer_id, src) so multi-sniffer copies never inflate rates
        bg_counts_per_sniffer: Counter[tuple[str, str]] = Counter()
        for f in bg_frames:
            if f.mode == 2:
                bg_counts_per_sniffer[(f.sniffer_id, f.src)] += 1
                self.observed_rlocs[f.src] += 1

        bg_rates = {
            key: count / max(0.1, self.baseline_s) for key, count in bg_counts_per_sniffer.items()
        }

        results: list[DiscoveryResult] = []
        claimed_rlocs: dict[str, str] = {}
        total = len(bulbs)

        for idx, bulb in enumerate(bulbs, start=1):
            if on_progress is not None:
                on_progress(idx, total, bulb)
            if settle_s > 0:
                await asyncio.sleep(settle_s)

            burst_task = asyncio.create_task(self._ping_burst(bulb.ipv6))
            frames = await _collect_frames_for(
                self.sniffer,
                self.burst_s,
                burst_task=burst_task,
            )

            counts_by_sniffer_src: Counter[tuple[str, str]] = Counter()
            rssi_by_sniffer_src: dict[tuple[str, str], list[int]] = defaultdict(list)
            for f in frames:
                if f.mode == 2:
                    key = (f.sniffer_id, f.src)
                    counts_by_sniffer_src[key] += 1
                    rssi_by_sniffer_src[key].append(f.rssi)
                    self.observed_rlocs[f.src] += 1

            # For each candidate src, pick the sniffer that observed the cleanest spike
            best_by_src: dict[str, tuple[float, str, int, float, float, str, float]] = {}
            for (sid, src), cnt in counts_by_sniffer_src.items():
                burst_rate = cnt / max(0.1, self.burst_s)
                bg_rate = bg_rates.get((sid, src), 0.0)
                spike = burst_rate - bg_rate
                med_rssi = float(statistics.median(rssi_by_sniffer_src[(sid, src)]))
                prev = best_by_src.get(src)
                if prev is None or (spike, med_rssi, cnt) > (prev[0], prev[6], prev[2]):
                    best_by_src[src] = (spike, src, cnt, bg_rate, burst_rate, sid, med_rssi)

            candidates = sorted(
                best_by_src.values(),
                key=lambda item: (item[0], item[2], item[6]),
                reverse=True,
            )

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

            top_spike, top_src, top_cnt, top_bg, top_burst, top_sid, med_rssi = candidates[0]
            second_spike = max(0.0, candidates[1][0]) if len(candidates) > 1 else 0.0
            confidence = round(top_spike / max(1e-6, top_spike + second_spike), 3)

            note = f"strongest on {top_sid} ({med_rssi:.0f} dBm)"
            if top_src in claimed_rlocs:
                if (
                    len(candidates) > 1
                    and candidates[1][1] not in claimed_rlocs
                    and candidates[1][0] >= self.min_spike_hz
                    and candidates[1][2] >= self.min_burst_frames
                ):
                    (
                        top_spike,
                        top_src,
                        top_cnt,
                        top_bg,
                        top_burst,
                        top_sid,
                        med_rssi,
                    ) = candidates[1]
                    note = f"Skipped shared relay; direct child on {top_sid} ({med_rssi:.0f} dBm)."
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
