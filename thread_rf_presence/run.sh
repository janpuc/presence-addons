#!/usr/bin/env bash
set -euo pipefail

OPTIONS_FILE="/data/options.json"
CONFIG_PATH="/config/config.yaml"
RECORDINGS_DIR="/share/presence_recordings"

mkdir -p /config "${RECORDINGS_DIR}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[presence] Seeding initial ${CONFIG_PATH} from default_config.yaml"
  cp /app/default_config.yaml "${CONFIG_PATH}"
fi

SIMULATE="false"
if [[ -f "${OPTIONS_FILE}" ]]; then
  SIMULATE="$(jq -r '.simulate // false' "${OPTIONS_FILE}")"
fi

# Sync HA App options into /config/config.yaml (preserving live-discovered RLOC16 values)
python3 - <<'PY'
import json
from pathlib import Path
from presence.config import load_config, save_config
from presence.models import BulbConfig, SnifferNodeConfig, normalize_hex_addr

cfg_path = Path("/config/config.yaml")
opt_path = Path("/data/options.json")
cfg = load_config(cfg_path)

if opt_path.exists():
    opts = json.loads(opt_path.read_text(encoding="utf-8"))
    cfg.sniffer.id = "living_room"
    cfg.sniffer.mode = str(opts.get("sniffer_mode") or "udp")
    cfg.sniffer.udp_port = int(opts.get("udp_port") or 5515)
    cfg.sniffer.serial_device = str(opts.get("serial_device") or "auto")
    cfg.sniffer.channel = int(opts.get("channel") or 15)
    cfg.sniffer.antenna = str(opts.get("antenna") or "internal")
    cfg.pinger.interval_ms = int(opts.get("ping_interval_ms") or 50)
    if opts.get("omr_prefix"):
        cfg.thread.omr_prefix = str(opts["omr_prefix"])

    opt_sniffers = opts.get("sniffers") or []
    if opt_sniffers:
        cfg.sniffers = [
            SnifferNodeConfig(
                id=str(s["id"]).strip().lower(),
                zone=str(s.get("zone") or s["id"]).strip().lower(),
                ip=str(s["ip"]).strip() if s.get("ip") else None,
            )
            for s in opt_sniffers
            if s.get("id")
        ]
        # Default fallback sniffer ID for legacy v0.2.x UDP frames without an explicit "id"
        cfg.sniffer.id = cfg.sniffers[0].id

    existing_rlocs = {b.name: b.rloc16 for b in cfg.bulbs if b.rloc16}
    opt_bulbs = opts.get("bulbs") or []
    if opt_bulbs:
        new_bulbs = []
        for item in opt_bulbs:
            name = str(item["name"])
            rloc = normalize_hex_addr(item.get("rloc16")) or existing_rlocs.get(name)
            extra_raw = item.get("extra_zones") or ""
            extra_zones = (
                [z.strip().lower() for z in extra_raw.split(",") if z.strip()]
                if isinstance(extra_raw, str)
                else [str(z).strip().lower() for z in extra_raw if str(z).strip()]
            )
            new_bulbs.append(
                BulbConfig(
                    name=name,
                    friendly_name=str(item.get("friendly_name") or name),
                    role=str(item.get("role") or "ceiling"),
                    zone=str(item.get("zone") or cfg.detector.zone).strip().lower(),
                    extra_zones=extra_zones,
                    ipv6=str(item["ipv6"]),
                    rloc16=rloc,
                )
            )
        cfg.bulbs = new_bulbs

cfg.recording.output_dir = "/share/presence_recordings"
cfg.recording.auto_record = bool(opts.get("auto_record", True)) if opt_path.exists() else True
cfg.recording.rotate_hours = 6.0
cfg.recording.max_sessions = 24
if cfg.detector.occupied_hold_s in (15.0, 45.0):
    cfg.detector.occupied_hold_s = 30.0
if cfg.detector.exit_score_threshold == 1.2:
    cfg.detector.exit_score_threshold = 0.9
if cfg.detector.stay_l2_delta_threshold_db == 2.2:
    cfg.detector.stay_l2_delta_threshold_db = 1.6
save_config(cfg, cfg_path)
print(
    f"[presence] Mode={cfg.sniffer.mode} udp_port={cfg.sniffer.udp_port} "
    f"ch={cfg.sniffer.channel} sniffers={len(cfg.sniffers)} bulbs={len(cfg.bulbs)} "
    f"recordings={cfg.recording.output_dir}"
)
PY

echo "[presence] Thread IPv6 routes visible inside HAOS container:"
ip -6 route show | grep -E 'fd[0-9a-f]{2}:|wpan' || true

ARGS=("run" "--config" "${CONFIG_PATH}" "--web" "--host" "0.0.0.0" "--port" "8080")
if [[ "${SIMULATE}" == "true" ]]; then
  ARGS+=("--simulate")
fi

echo "[presence] Starting: presence ${ARGS[*]}"
exec presence "${ARGS[@]}"
