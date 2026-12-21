# Thread RF Presence Apps

Home Assistant App repository for the **Thread RF Presence Engine** (passive IEEE 802.15.4 RSSI presence detection using Thread smart bulbs and a Seeed Studio XIAO ESP32-C6 sniffer).

## Installation

1. In Home Assistant open **Settings -> Apps -> Add-on Store -> (three dots) -> Repositories**
2. Add `https://github.com/janpuc/presence-addons`
3. Install **Thread RF Presence Engine**
4. Configure your Thread channel, UDP port (`5515`), `omr_prefix`, and `bulbs` list in the App **Configuration** tab, then start the App and open **RF Presence** from the sidebar
