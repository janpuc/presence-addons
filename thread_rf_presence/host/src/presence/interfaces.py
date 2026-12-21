"""Abstract interfaces for Phase 1 and Phase 2 extensibility.

Keeping SnifferSource, Pinger, FeatureExtractor, Detector, and Publisher
decoupled lets Phase 2 add remote Wi-Fi UDP sniffers, multi-zone HMM fusion,
and Home Assistant MQTT Auto-Discovery without rewriting core logic.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from .models import BulbConfig, PresenceState, RawFrame, RayFeatures


@runtime_checkable
class SnifferSource(Protocol):
    """Async stream of parsed IEEE 802.15.4 frames from a sniffer."""

    sniffer_id: str

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def frames(self) -> AsyncIterator[RawFrame]: ...

    async def set_channel(self, channel: int) -> None: ...


@runtime_checkable
class Pinger(Protocol):
    """Unicast beacon pinger keeping Thread bulbs actively transmitting."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def ping_once(self, ipv6: str) -> bool: ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """Maintains sliding-window RF features per (sniffer, bulb) ray."""

    def ingest(self, frame: RawFrame) -> None: ...

    def snapshot(self, now: float, *, room_quiet: bool) -> list[RayFeatures]: ...

    def reset_baselines(self) -> None: ...


@runtime_checkable
class Detector(Protocol):
    """Computes room occupancy state from ray feature snapshots."""

    def evaluate(self, features: list[RayFeatures], now: float) -> PresenceState: ...


@runtime_checkable
class Publisher(Protocol):
    """Optional external state publisher (Phase 2: MQTT Auto-Discovery to HA)."""

    async def start(self) -> None: ...

    async def publish(self, state: PresenceState, features: list[RayFeatures]) -> None: ...

    async def stop(self) -> None: ...


@runtime_checkable
class BulbRegistry(Protocol):
    """Lookup helper for mapping RLOC16 addresses to bulb metadata."""

    def by_rloc16(self, rloc16: str) -> BulbConfig | None: ...
