# Thread RF Presence Engine

Passive IEEE 802.15.4 RSSI presence detection using Thread smart bulbs as beacons and a Seeed Studio XIAO ESP32-C6 sniffer streaming batched JSONL frames over Wi-Fi UDP (or USB serial).

## Configuration

- `sniffer_mode`: `udp` (default, wireless batched Wi-Fi UDP on port 5515) or `serial` (direct USB-C passthrough).
- `udp_port`: UDP port listening for XIAO ESP32-C6 batches (default `5515`).
- `channel`: Active Thread IEEE 802.15.4 channel (`11` to `26`).
- `ping_interval_ms`: Staggered unicast ICMPv6 ping interval across configured bulbs (default `100` ms).
- `omr_prefix`: Thread OMR IPv6 prefix (for route diagnostics).
- `bulbs`: List of Thread bulbs (`name`, `friendly_name`, `role: ceiling|standing`, `ipv6`, optional cached `rloc16`).

## Usage

Open **RF Presence** in the Home Assistant sidebar, click **Discover RLOC16** to bind each bulb's live short address, and use the label buttons plus **Start Recording** to capture feasibility sessions into `/share/presence_recordings/`.
