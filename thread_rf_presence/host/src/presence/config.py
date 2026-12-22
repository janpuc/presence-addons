"""YAML configuration loading, saving, and XIAO ESP32-C6 USB auto-detection."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import yaml

from .models import (
    AppConfig,
    BulbConfig,
    DetectorConfig,
    PingerConfig,
    RecordingConfig,
    SnifferConfig,
    SnifferNodeConfig,
    ThreadConfig,
    normalize_hex_addr,
)

ESPRESSIF_USB_VID = 0x303A
ESPRESSIF_USB_JTAG_PID = 0x1001


def auto_detect_serial_device() -> str | None:
    """Locate an attached XIAO ESP32-C6 USB Serial/JTAG device cleanly.

    Prefers stable /dev/serial/by-id symlinks over volatile /dev/ttyACM* names,
    and explicitly ignores Nabu Casa ZBT-1/ZBT-2/SkyConnect Thread radios.
    """
    by_id_dir = "/dev/serial/by-id"
    if os.path.isdir(by_id_dir):
        candidates = sorted(glob.glob(os.path.join(by_id_dir, "*")))
        for path in candidates:
            name = os.path.basename(path).lower()
            if any(skip in name for skip in ("nabu", "zbt", "skyconnect", "silabs", "cp210")):
                continue
            if "espressif" in name or "303a" in name or "jtag" in name:
                return path

    try:
        from serial.tools import list_ports

        for port in list_ports.comports():
            if port.vid == ESPRESSIF_USB_VID and port.pid == ESPRESSIF_USB_JTAG_PID:
                real_dev = os.path.realpath(port.device)
                if os.path.isdir(by_id_dir):
                    for link in sorted(glob.glob(os.path.join(by_id_dir, "*"))):
                        if os.path.realpath(link) == real_dev:
                            return link
                return port.device
            if port.vid == ESPRESSIF_USB_VID:
                return port.device
    except Exception:
        pass

    return None


def resolve_serial_device(configured: str) -> str:
    """Resolve 'auto' to a discovered USB serial path or return explicit path."""
    if configured.strip().lower() != "auto":
        return configured
    detected = auto_detect_serial_device()
    if detected is None:
        raise FileNotFoundError(
            "No XIAO ESP32-C6 USB Serial/JTAG device (VID:PID 303a:1001) found under "
            "/dev/serial/by-id or serial ports. Attach the device or pass --device explicitly."
        )
    return detected


def _parse_extra_zones(raw_val: Any) -> list[str]:
    if not raw_val:
        return []
    if isinstance(raw_val, str):
        return [z.strip().lower() for z in raw_val.split(",") if z.strip()]
    if isinstance(raw_val, list):
        return [str(z).strip().lower() for z in raw_val if str(z).strip()]
    return []


def load_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from YAML."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    sniffer_raw = raw.get("sniffer") or {}
    sniffers_raw = raw.get("sniffers") or []
    thread_raw = raw.get("thread") or {}
    pinger_raw = raw.get("pinger") or {}
    detector_raw = raw.get("detector") or {}
    recording_raw = raw.get("recording") or {}
    bulbs_raw = raw.get("bulbs") or []

    sniffer_mode = str(sniffer_raw.get("mode", "serial")).strip().lower()
    if sniffer_mode not in ("serial", "udp"):
        raise ValueError(f"Invalid sniffer.mode {sniffer_mode!r}; must be 'serial' or 'udp'")

    sniffer = SnifferConfig(
        id=str(sniffer_raw.get("id", "living_room")),
        mode=sniffer_mode,  # type: ignore[arg-type]
        serial_device=str(sniffer_raw.get("serial_device", "auto")),
        baudrate=int(sniffer_raw.get("baudrate", 115200)),
        udp_bind_host=str(sniffer_raw.get("udp_bind_host", "0.0.0.0")),
        udp_port=int(sniffer_raw.get("udp_port", 5515)),
        channel=int(sniffer_raw.get("channel", 15)),
        antenna=sniffer_raw.get("antenna", "internal"),
    )
    if not (11 <= sniffer.channel <= 26):
        raise ValueError(f"Invalid IEEE 802.15.4 channel {sniffer.channel}; must be 11-26")

    thread = ThreadConfig(
        network_name=str(thread_raw.get("network_name", "")),
        pan_id=str(thread_raw.get("pan_id", "")),
        omr_prefix=str(thread_raw.get("omr_prefix", "")),
    )

    pinger = PingerConfig(
        interval_ms=int(pinger_raw.get("interval_ms", 100)),
        payload_bytes=int(pinger_raw.get("payload_bytes", 12)),
        timeout_s=float(pinger_raw.get("timeout_s", 1.0)),
    )
    if pinger.interval_ms < 20:
        raise ValueError(f"pinger.interval_ms={pinger.interval_ms} is dangerously low (< 20 ms)")

    detector = DetectorConfig(
        zone=str(detector_raw.get("zone", "living_room")),
        window_median_s=float(detector_raw.get("window_median_s", 1.0)),
        window_variance_s=float(detector_raw.get("window_variance_s", 3.0)),
        window_shadow_s=float(detector_raw.get("window_shadow_s", 5.0)),
        baseline_quiet_s=float(detector_raw.get("baseline_quiet_s", 60.0)),
        baseline_ema_alpha=float(detector_raw.get("baseline_ema_alpha", 0.02)),
        motion_std_threshold_db=float(detector_raw.get("motion_std_threshold_db", 1.8)),
        shadow_delta_threshold_db=float(detector_raw.get("shadow_delta_threshold_db", 2.5)),
        stay_motion_std_threshold_db=float(detector_raw.get("stay_motion_std_threshold_db", 1.45)),
        stay_shadow_delta_threshold_db=float(
            detector_raw.get("stay_shadow_delta_threshold_db", 1.6)
        ),
        stay_l2_delta_threshold_db=float(detector_raw.get("stay_l2_delta_threshold_db", 1.8)),
        reliable_rssi_floor_dbm=float(detector_raw.get("reliable_rssi_floor_dbm", -77.0)),
        positive_heal_delta_db=float(detector_raw.get("positive_heal_delta_db", 1.2)),
        positive_heal_s=float(detector_raw.get("positive_heal_s", 45.0)),
        static_stale_s=float(detector_raw.get("static_stale_s", 900.0)),
        deep_shadow_delta_db=float(detector_raw.get("deep_shadow_delta_db", 4.0)),
        deep_shadow_stale_s=float(detector_raw.get("deep_shadow_stale_s", 3600.0)),
        standing_weight=float(detector_raw.get("standing_weight", 1.6)),
        ceiling_weight=float(detector_raw.get("ceiling_weight", 1.0)),
        min_active_bulbs=int(detector_raw.get("min_active_bulbs", 2)),
        enter_score_threshold=float(detector_raw.get("enter_score_threshold", 2.2)),
        exit_score_threshold=float(detector_raw.get("exit_score_threshold", 0.9)),
        occupied_hold_s=float(detector_raw.get("occupied_hold_s", 30.0)),
    )

    recording = RecordingConfig(
        output_dir=str(recording_raw.get("output_dir", "recordings")),
        auto_record=bool(recording_raw.get("auto_record", False)),
        rotate_hours=float(recording_raw.get("rotate_hours", 6.0)),
        max_sessions=int(recording_raw.get("max_sessions", 24)),
    )

    sniffers: list[SnifferNodeConfig] = []
    for item in sniffers_raw:
        sid = str(item["id"]).strip().lower()
        szone = str(item.get("zone") or sid).strip().lower()
        sip = str(item["ip"]).strip() if item.get("ip") else None
        sniffers.append(SnifferNodeConfig(id=sid, zone=szone, ip=sip))

    bulbs: list[BulbConfig] = []
    for item in bulbs_raw:
        role = item.get("role", "ceiling")
        if role not in ("ceiling", "standing"):
            raise ValueError(f"Invalid bulb role {role!r} for {item.get('name')!r}")
        bulbs.append(
            BulbConfig(
                name=str(item["name"]),
                ipv6=str(item["ipv6"]),
                role=role,
                zone=str(item.get("zone", detector.zone)).strip().lower(),
                extra_zones=_parse_extra_zones(item.get("extra_zones")),
                friendly_name=str(item.get("friendly_name", item["name"])),
                model=str(item.get("model", "")),
                matter_node_id=item.get("matter_node_id"),
                rloc16=normalize_hex_addr(item.get("rloc16")),
                ext_mac=item.get("ext_mac"),
            )
        )

    return AppConfig(
        sniffer=sniffer,
        sniffers=sniffers,
        thread=thread,
        pinger=pinger,
        detector=detector,
        recording=recording,
        bulbs=bulbs,
    )


def save_config(cfg: AppConfig, path: str | Path) -> None:
    """Persist an AppConfig cleanly to YAML (used after RLOC16 discovery)."""
    data: dict[str, Any] = {
        "sniffer": {
            "id": cfg.sniffer.id,
            "mode": cfg.sniffer.mode,
            "serial_device": cfg.sniffer.serial_device,
            "baudrate": cfg.sniffer.baudrate,
            "udp_bind_host": cfg.sniffer.udp_bind_host,
            "udp_port": cfg.sniffer.udp_port,
            "channel": cfg.sniffer.channel,
            "antenna": cfg.sniffer.antenna,
        },
        "thread": {
            "network_name": cfg.thread.network_name,
            "pan_id": cfg.thread.pan_id,
            "omr_prefix": cfg.thread.omr_prefix,
        },
        "pinger": {
            "interval_ms": cfg.pinger.interval_ms,
            "payload_bytes": cfg.pinger.payload_bytes,
            "timeout_s": cfg.pinger.timeout_s,
        },
        "detector": {
            "zone": cfg.detector.zone,
            "window_median_s": cfg.detector.window_median_s,
            "window_variance_s": cfg.detector.window_variance_s,
            "window_shadow_s": cfg.detector.window_shadow_s,
            "baseline_quiet_s": cfg.detector.baseline_quiet_s,
            "baseline_ema_alpha": cfg.detector.baseline_ema_alpha,
            "motion_std_threshold_db": cfg.detector.motion_std_threshold_db,
            "shadow_delta_threshold_db": cfg.detector.shadow_delta_threshold_db,
            "stay_motion_std_threshold_db": cfg.detector.stay_motion_std_threshold_db,
            "stay_shadow_delta_threshold_db": cfg.detector.stay_shadow_delta_threshold_db,
            "stay_l2_delta_threshold_db": cfg.detector.stay_l2_delta_threshold_db,
            "reliable_rssi_floor_dbm": cfg.detector.reliable_rssi_floor_dbm,
            "positive_heal_delta_db": cfg.detector.positive_heal_delta_db,
            "positive_heal_s": cfg.detector.positive_heal_s,
            "static_stale_s": cfg.detector.static_stale_s,
            "deep_shadow_delta_db": cfg.detector.deep_shadow_delta_db,
            "deep_shadow_stale_s": cfg.detector.deep_shadow_stale_s,
            "standing_weight": cfg.detector.standing_weight,
            "ceiling_weight": cfg.detector.ceiling_weight,
            "min_active_bulbs": cfg.detector.min_active_bulbs,
            "enter_score_threshold": cfg.detector.enter_score_threshold,
            "exit_score_threshold": cfg.detector.exit_score_threshold,
            "occupied_hold_s": cfg.detector.occupied_hold_s,
        },
        "recording": {
            "output_dir": cfg.recording.output_dir,
            "auto_record": cfg.recording.auto_record,
            "rotate_hours": cfg.recording.rotate_hours,
            "max_sessions": cfg.recording.max_sessions,
        },
    }

    if cfg.sniffers:
        data["sniffers"] = [
            {k: v for k, v in {"id": s.id, "zone": s.zone, "ip": s.ip}.items() if v is not None}
            for s in cfg.sniffers
        ]

    data["bulbs"] = [
        {
            k: v
            for k, v in {
                "name": b.name,
                "friendly_name": b.friendly_name,
                "zone": b.zone,
                "extra_zones": b.extra_zones or None,
                "role": b.role,
                "model": b.model or None,
                "matter_node_id": b.matter_node_id,
                "ipv6": b.ipv6,
                "rloc16": b.rloc16,
                "ext_mac": b.ext_mac,
            }.items()
            if v is not None or k == "rloc16"
        }
        for b in cfg.bulbs
    ]

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
