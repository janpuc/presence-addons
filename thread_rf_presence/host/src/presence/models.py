"""Core data models for the Thread RF presence engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BulbRole = Literal["ceiling", "standing"]
GroundTruthLabel = Literal[
    "unlabeled",
    "empty",
    "empty_with_bunnies",
    "walking",
    "sitting",
    "bunny_near_sniffer",
]

VALID_LABELS: tuple[GroundTruthLabel, ...] = (
    "unlabeled",
    "empty",
    "empty_with_bunnies",
    "walking",
    "sitting",
    "bunny_near_sniffer",
)


def normalize_hex_addr(addr: str | None) -> str | None:
    """Normalize a 16-bit RLOC16 or 64-bit extended address to lowercase 0x-prefixed hex."""
    if addr is None:
        return None
    text = addr.strip().lower()
    if not text:
        return None
    if text.startswith("0x"):
        text = text[2:]
    try:
        value = int(text, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex address: {addr!r}") from exc
    if len(text) <= 4 and value <= 0xFFFF:
        return f"0x{value:04x}"
    return f"0x{value:016x}"


@dataclass(slots=True)
class RawFrame:
    """One IEEE 802.15.4 frame parsed by a sniffer node."""

    sniffer_id: str
    host_ts: float
    device_ts_us: int
    src: str
    mode: int  # 2 = short RLOC16, 3 = extended 64-bit
    rssi: int
    lqi: int
    frame_type: int


@dataclass(slots=True)
class BulbConfig:
    """Configuration for a single Thread bulb RF beacon."""

    name: str
    ipv6: str
    role: BulbRole = "ceiling"
    zone: str = "living_room"
    extra_zones: list[str] = field(default_factory=list)
    friendly_name: str = ""
    model: str = ""
    matter_node_id: int | None = None
    rloc16: str | None = None
    ext_mac: str | None = None

    def __post_init__(self) -> None:
        if not self.friendly_name:
            self.friendly_name = self.name
        if self.rloc16 is not None:
            self.rloc16 = normalize_hex_addr(self.rloc16)
        self.extra_zones = [
            z.strip().lower() for z in self.extra_zones if z and z.strip().lower() != self.zone
        ]


@dataclass(slots=True)
class SnifferNodeConfig:
    """Configuration for one physical XIAO ESP32-C6 sniffer node."""

    id: str
    zone: str
    ip: str | None = None


@dataclass(slots=True)
class SnifferNodeStatus:
    """Live telemetry snapshot for one physical XIAO ESP32-C6 sniffer node."""

    id: str
    zone: str
    ip: str | None = None
    last_seen_ts: float | None = None
    frames_rx: int = 0
    udp_packets: int = 0
    wifi_rssi: int | None = None
    channel: int | None = None
    dropped: int = 0
    online: bool = False


@dataclass(slots=True)
class SnifferConfig:
    """Configuration for the local USB or wireless batched-UDP sniffer listener."""

    id: str = "living_room"
    mode: Literal["serial", "udp"] = "serial"
    serial_device: str = "auto"
    baudrate: int = 115200
    udp_bind_host: str = "0.0.0.0"
    udp_port: int = 5515
    channel: int = 15
    antenna: Literal["internal", "external"] = "internal"


@dataclass(slots=True)
class ThreadConfig:
    """Metadata for the active Thread network."""

    network_name: str = ""
    pan_id: str = ""
    omr_prefix: str = ""


@dataclass(slots=True)
class PingerConfig:
    """Staggered unicast ICMPv6 pinger settings."""

    interval_ms: int = 100
    payload_bytes: int = 12
    timeout_s: float = 1.0


@dataclass(slots=True)
class DetectorConfig:
    """Sliding-window feature extraction and presence rule parameters."""

    zone: str = "living_room"
    window_median_s: float = 1.0
    window_variance_s: float = 3.0
    window_shadow_s: float = 5.0
    baseline_quiet_s: float = 60.0
    baseline_ema_alpha: float = 0.02
    motion_std_threshold_db: float = 1.8
    shadow_delta_threshold_db: float = 2.5
    stay_motion_std_threshold_db: float = 1.45
    stay_shadow_delta_threshold_db: float = 1.6
    stay_l2_delta_threshold_db: float = 1.8
    reliable_rssi_floor_dbm: float = -77.0
    positive_heal_delta_db: float = 1.2
    positive_heal_s: float = 45.0
    static_stale_s: float = 900.0
    deep_shadow_delta_db: float = 4.0
    deep_shadow_stale_s: float = 3600.0
    standing_weight: float = 1.6
    ceiling_weight: float = 1.0
    min_active_bulbs: int = 2
    enter_score_threshold: float = 2.2
    exit_score_threshold: float = 0.9
    occupied_hold_s: float = 30.0


@dataclass(slots=True)
class RecordingConfig:
    """Feasibility and continuous session recording settings."""

    output_dir: str = "recordings"
    auto_record: bool = False
    rotate_hours: float = 6.0
    max_sessions: int = 24


@dataclass(slots=True)
class AppConfig:
    """Top-level configuration object loaded from config.yaml."""

    sniffer: SnifferConfig = field(default_factory=SnifferConfig)
    sniffers: list[SnifferNodeConfig] = field(default_factory=list)
    thread: ThreadConfig = field(default_factory=ThreadConfig)
    pinger: PingerConfig = field(default_factory=PingerConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    bulbs: list[BulbConfig] = field(default_factory=list)


@dataclass(slots=True)
class RayFeatures:
    """Extracted sliding-window RF features for one (sniffer_id, bulb_name) ray."""

    sniffer_id: str
    bulb_name: str
    friendly_name: str
    role: BulbRole
    rloc16: str | None
    timestamp: float
    last_rssi: int | None
    median_rssi_1s: float | None
    std_rssi_3s: float
    var_rssi_3s: float
    packet_rate_hz: float
    baseline_ema: float | None
    baseline_std_ema: float
    baseline_delta: float | None
    baseline_frozen: bool
    sample_count_1s: int
    sample_count_3s: int
    recent_medians: list[float] = field(default_factory=list)
    zone: str = "living_room"
    ray_key: str = ""

    def __post_init__(self) -> None:
        if not self.ray_key:
            self.ray_key = f"{self.sniffer_id}:{self.bulb_name}"


@dataclass(slots=True)
class PresenceState:
    """Zone-level occupancy inference snapshot."""

    zone: str
    timestamp: float
    score: float
    occupied: bool
    state: Literal["empty", "motion", "occupied_static"]
    active_bulbs: list[str]
    standing_active: bool
    ceiling_active_count: int
    quiet_seconds: float
    baseline_frozen: bool
    bulb_scores: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class DiscoveryResult:
    """Outcome of RLOC16 auto-discovery for a single bulb."""

    bulb_name: str
    ipv6: str
    previous_rloc16: str | None
    discovered_rloc16: str | None
    burst_frames: int
    background_rate_hz: float
    burst_rate_hz: float
    spike_hz: float
    median_rssi: float | None
    confidence: float
    note: str = ""
