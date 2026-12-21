"""Two-pass sequential RLOC16 auto-discovery mapper for Thread bulbs across 1+ sniffers.

Pass 1 pings each configured bulb IPv6 exclusively at ~5 Hz and records per-(sniffer, src)
rate spikes for every bulb burst.

Pass 2 filters out Thread Border Routers (which transmit every ping request and therefore
spike on EVERY bulb) and shared intermediate relay routers by computing each candidate
RLOC16's exclusivity ratio across all bursts, assigning the most exclusive RLOC16 matches
first so child bulbs claim their direct child RLOC16 before parent routers claim theirs.
"""

from __future__ import annotations

import asyncio
import contextlib
import statistics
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
    """Collect all frames from `sniffer` for the full `duration_s` window.

    Uses a single outer timeout around `async for` instead of per-frame
    `asyncio.wait_for(stream.__anext__(), timeout=...)`, because timing out an
    async generator's `__anext__` cancels the generator and drops all remaining
    batches when wireless sniffers flush on 500 ms intervals.
    """
    collected: list[RawFrame] = []

    async def _drain() -> None:
        async for frame in sniffer.frames():
            collected.append(frame)

    try:
        await asyncio.wait_for(_drain(), timeout=duration_s)
    except TimeoutError:
        pass
    finally:
        if burst_task is not None and not burst_task.done():
            burst_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await burst_task
    return collected


class RLOC16Discoverer:
    """Maps configured bulb IPv6 addresses to their live Thread RLOC16 short addresses."""

    def __init__(
        self,
        sniffer: SnifferSource,
        pinger: Pinger,
        *,
        baseline_s: float = 2.0,
        burst_s: float = 3.5,
        ping_hz: float = 5.0,
        min_spike_hz: float = 1.2,
        min_burst_frames: int = 3,
        min_exclusivity: float = 0.45,
    ) -> None:
        self.sniffer = sniffer
        self.pinger = pinger
        self.baseline_s = baseline_s
        self.burst_s = burst_s
        self.ping_hz = ping_hz
        self.min_spike_hz = min_spike_hz
        self.min_burst_frames = min_burst_frames
        self.min_exclusivity = min_exclusivity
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
        exclude_rlocs: set[str] | None = None,
        on_progress: Callable[[int, int, BulbConfig], None] | None = None,
    ) -> list[DiscoveryResult]:
        """Discover RLOC16 mappings for every bulb using a 2-pass exclusivity matrix."""
        if not bulbs:
            return []

        bg_frames = await _collect_frames_for(self.sniffer, self.baseline_s)
        bg_counts_per_sniffer: Counter[tuple[str, str]] = Counter()
        for f in bg_frames:
            if f.mode == 2:
                bg_counts_per_sniffer[(f.sniffer_id, f.src)] += 1
                self.observed_rlocs[f.src] += 1

        bg_rates = {
            key: count / max(0.1, self.baseline_s) for key, count in bg_counts_per_sniffer.items()
        }

        # Pass 1: collect best-sniffer spike stats for every (bulb, src)
        # Entry tuple: (spike_hz, cnt, bg_rate, burst_rate, best_sniffer_id, med_rssi)
        burst_matrix: list[dict[str, tuple[float, int, float, float, str, float]]] = []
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

            best_by_src: dict[str, tuple[float, int, float, float, str, float]] = {}
            for (sid, src), cnt in counts_by_sniffer_src.items():
                burst_rate = cnt / max(0.1, self.burst_s)
                bg_rate = bg_rates.get((sid, src), 0.0)
                spike = burst_rate - bg_rate
                med_rssi = float(statistics.median(rssi_by_sniffer_src[(sid, src)]))
                prev = best_by_src.get(src)
                if prev is None or (spike, med_rssi, cnt) > (prev[0], prev[5], prev[1]):
                    best_by_src[src] = (spike, cnt, bg_rate, burst_rate, sid, med_rssi)

            burst_matrix.append(best_by_src)

        # Pass 2: compute cross-bulb spike totals to reject Border Routers & shared relays
        src_total_spike: dict[str, float] = defaultdict(float)
        src_burst_hits: Counter[str] = Counter()
        for row in burst_matrix:
            for src, (spike, cnt, _bg, _br, _sid, _rssi) in row.items():
                if spike >= self.min_spike_hz and cnt >= self.min_burst_frames:
                    src_total_spike[src] += spike
                    src_burst_hits[src] += 1

        # A Border Router transmits pings for almost every bulb; reject any src spiking on
        # > 50% of bursts when testing 3+ bulbs (or >= 3 bulbs with low exclusivity).
        blocked_relays: set[str] = set()
        if len(bulbs) >= 3:
            for src, hits in src_burst_hits.items():
                if hits >= max(3, int(len(bulbs) * 0.5)):
                    blocked_relays.add(src)

        excluded = set(exclude_rlocs or ())

        # Build scored candidate pairs across all (bulb_idx, src) and assign uniquely,
        # prioritizing highest exclusivity first so child devices claim their own RLOC16
        # before parent routers claim theirs.
        pair_candidates: list[
            tuple[float, float, float, int, str, tuple[float, int, float, float, str, float]]
        ] = []
        for b_idx, row in enumerate(burst_matrix):
            for src, stats in row.items():
                spike, cnt, _bg, _br, _sid, med_rssi = stats
                if spike < self.min_spike_hz or cnt < self.min_burst_frames:
                    continue
                if src in blocked_relays or src in excluded:
                    continue
                total_sp = max(spike, src_total_spike.get(src, spike))
                exclusivity = spike / total_sp
                if len(bulbs) >= 2 and exclusivity < self.min_exclusivity:
                    continue
                # Slight preference for child-id or stronger RSSI when exclusivity ties
                pair_candidates.append((exclusivity, spike, med_rssi, b_idx, src, stats))

        pair_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

        assigned_bulb: dict[
            int, tuple[str, float, tuple[float, int, float, float, str, float]]
        ] = {}
        claimed_src: set[str] = set()

        for exclusivity, _spike, _rssi, b_idx, src, stats in pair_candidates:
            if b_idx in assigned_bulb or src in claimed_src:
                continue
            assigned_bulb[b_idx] = (src, exclusivity, stats)
            claimed_src.add(src)

        # Second chance for parent routers that relayed 1-2 child bulbs whose children already
        # claimed their own RLOC16s (exclusivity across remaining unassigned bulbs is now high).
        if len(assigned_bulb) < len(bulbs):
            rem_total_spike: dict[str, float] = defaultdict(float)
            for b_idx, row in enumerate(burst_matrix):
                if b_idx in assigned_bulb:
                    continue
                for src, (spike, cnt, _bg, _br, _sid, _rssi) in row.items():
                    if (
                        spike >= self.min_spike_hz
                        and cnt >= self.min_burst_frames
                        and src not in blocked_relays
                        and src not in claimed_src
                        and src not in excluded
                    ):
                        rem_total_spike[src] += spike

            rem_candidates: list[
                tuple[float, float, float, int, str, tuple[float, int, float, float, str, float]]
            ] = []
            for b_idx, row in enumerate(burst_matrix):
                if b_idx in assigned_bulb:
                    continue
                for src, stats in row.items():
                    spike, cnt, _bg, _br, _sid, med_rssi = stats
                    if (
                        spike < self.min_spike_hz
                        or cnt < self.min_burst_frames
                        or src in blocked_relays
                        or src in claimed_src
                        or src in excluded
                    ):
                        continue
                    exclusivity = spike / max(spike, rem_total_spike.get(src, spike))
                    if len(bulbs) >= 2 and exclusivity < self.min_exclusivity:
                        continue
                    rem_candidates.append((exclusivity, spike, med_rssi, b_idx, src, stats))

            rem_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            for exclusivity, _spike, _rssi, b_idx, src, stats in rem_candidates:
                if b_idx in assigned_bulb or src in claimed_src:
                    continue
                assigned_bulb[b_idx] = (src, exclusivity, stats)
                claimed_src.add(src)

        results: list[DiscoveryResult] = []
        for b_idx, bulb in enumerate(bulbs):
            match = assigned_bulb.get(b_idx)
            if match is None:
                results.append(
                    DiscoveryResult(
                        bulb_name=bulb.name,
                        ipv6=bulb.ipv6,
                        previous_rloc16=bulb.rloc16,
                        discovered_rloc16=None,
                        burst_frames=0,
                        background_rate_hz=0.0,
                        burst_rate_hz=0.0,
                        spike_hz=0.0,
                        median_rssi=None,
                        confidence=0.0,
                        note="No unique RLOC16 spiked (only shared border/relay routers seen).",
                    )
                )
                continue

            src, exclusivity, (spike, cnt, bg_rate, burst_rate, sid, med_rssi) = match
            results.append(
                DiscoveryResult(
                    bulb_name=bulb.name,
                    ipv6=bulb.ipv6,
                    previous_rloc16=bulb.rloc16,
                    discovered_rloc16=src,
                    burst_frames=cnt,
                    background_rate_hz=round(bg_rate, 2),
                    burst_rate_hz=round(burst_rate, 2),
                    spike_hz=round(spike, 2),
                    median_rssi=med_rssi,
                    confidence=round(exclusivity, 3),
                    note=f"unique on {sid} ({med_rssi:.0f} dBm)",
                )
            )

        return results
