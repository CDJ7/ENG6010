"""Drive the real Go2 from the laptop keyboard over the lab router (WebRTC), nothing recorded. For putting the dog
back on the start mark between runs.

    ~/go2venv/bin/python drive_keyboard.py                 # dog at 192.168.0.10
    ~/go2venv/bin/python drive_keyboard.py --ip 192.168.0.11

Keys (global while this runs): W/S forward/back, A/D strafe, Q/E turn, SPACE stop, R stand up, F stand down,
ESC = quit (always ends with StopMove). Speed common/wifi_link.KEY_SPEED (0.40 m/s) with the 10 cm LiDAR guard.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.paths import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="192.168.0.10")
    ap.add_argument("--aes-key")
    a = ap.parse_args()
    setup()
    from common.wifi_link import KEY_HELP, QuietTTY, WifiLink
    print("Connecting to the dog ...", flush=True)
    link = WifiLink(ip=a.ip, aes_key=a.aes_key, control=True, stand=False, keyboard=True)
    print(KEY_HELP.replace("ESC = STOP RECORDING", "ESC = QUIT"), flush=True)
    print("Driving. ESC to quit.", flush=True)
    try:
        with QuietTTY():
            while not link.tele.quit_event.is_set():
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print("Stopped (StopMove sent).")


if __name__ == "__main__":
    main()
