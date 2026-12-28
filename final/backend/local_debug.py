import time
from typing import Tuple

import cv2
import numpy as np
import requests


BASE_URL = "http://127.0.0.1:8000"


def fetch_frame(width: int = 640, height: int = 480) -> np.ndarray:
    url = f"{BASE_URL}/sim/frame?width={width}&height={height}&_={int(time.time()*1000)}"
    resp = requests.get(url, timeout=5)
    resp.raise_for_status()
    data = np.frombuffer(resp.content, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def send_command(label: str, speed: float) -> Tuple[bool, str]:
    url = f"{BASE_URL}/command"
    payload = {"label": label, "speed": speed}
    try:
        r = requests.post(url, json=payload, timeout=5)
        ok = r.status_code == 200
        return ok, r.text
    except Exception as e:
        return False, str(e)


def main() -> None:
    # Health check
    try:
        h = requests.get(f"{BASE_URL}/health", timeout=5)
        print("[health]", h.status_code, h.text)
    except Exception as e:
        print("[health] failed:", e)

    speed = 10.0
    print("Controls: W(front) S(back) A(left) D(right) I(up) K(down) F(flip) +/- speed, SPACE(stop), Q(quit)")
    while True:
        try:
            frame = fetch_frame(640, 480)
        except Exception as e:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, f"fetch error: {e}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        cv2.putText(frame, f"speed: {speed}", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.imshow("Sim", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            ok, txt = send_command("stop", speed)
            print("[cmd] stop ->", ok, txt)
        elif key == ord('w'):
            ok, txt = send_command("front", speed)
            print("[cmd] front ->", ok, txt)
        elif key == ord('s'):
            ok, txt = send_command("back", speed)
            print("[cmd] back ->", ok, txt)
        elif key == ord('a'):
            ok, txt = send_command("left", speed)
            print("[cmd] left ->", ok, txt)
        elif key == ord('d'):
            ok, txt = send_command("right", speed)
            print("[cmd] right ->", ok, txt)
        elif key == ord('i'):
            ok, txt = send_command("up", speed)
            print("[cmd] up ->", ok, txt)
        elif key == ord('k'):
            ok, txt = send_command("down", speed)
            print("[cmd] down ->", ok, txt)
        elif key == ord('f'):
            ok, txt = send_command("flip", speed)
            print("[cmd] flip ->", ok, txt)
        elif key == ord('+') or key == ord('='):
            speed = min(50.0, speed + 1.0)
        elif key == ord('-'):
            speed = max(1.0, speed - 1.0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


