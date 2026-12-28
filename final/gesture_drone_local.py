from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


def try_import_mediapipe():
    try:
        import mediapipe as mp  # type: ignore
        return mp
    except Exception as e:
        print("[Error] mediapipe is not installed. Install with: pip install mediapipe opencv-python pybullet", file=sys.stderr)
        raise e


def try_import_pybullet():
    try:
        import pybullet as p  # type: ignore
        import pybullet_data  # type: ignore
        return p, pybullet_data
    except Exception as e:
        print("[Warn] pybullet not available. Simulation disabled.")
        return None, None


@dataclass
class Velocity:
    linear: Tuple[float, float, float]
    angular: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class DroneSim:
    def __init__(self) -> None:
        self.p, self.pd = try_import_pybullet()
        self.enabled = self.p is not None
        if not self.enabled:
            self.cid = None
            self.drone = None
            return
        # Prefer GUI; fall back to DIRECT
        try:
            self.cid = self.p.connect(self.p.GUI)
            print("[Sim] PyBullet GUI connected")
        except Exception:
            self.cid = self.p.connect(self.p.DIRECT)
            print("[Sim] PyBullet DIRECT connected")
        if self.pd is not None:
            self.p.setAdditionalSearchPath(self.pd.getDataPath())
        self.p.setGravity(0, 0, -9.8)
        self.p.loadURDF("plane.urdf")
        self.drone = self.p.loadURDF("r2d2.urdf", [0, 0, 0])

    def apply(self, velocity: Velocity) -> None:
        if not self.enabled:
            return
        self.p.resetBaseVelocity(self.drone, linearVelocity=velocity.linear, angularVelocity=velocity.angular)
        self.p.stepSimulation()

    def flip(self, angular_speed: float = 8.0, steps: int = 4, hz: int = 240) -> None:
        if not self.enabled:
            return
        for _ in range(steps):
            self.apply(Velocity(linear=(0, 0, 0), angular=(angular_speed, 0, 0)))
            time.sleep(1 / hz)
        self.apply(Velocity(linear=(0, 0, 0), angular=(0, 0, 0)))

    def stop(self) -> None:
        if not self.enabled:
            return
        self.apply(Velocity(linear=(0, 0, 0), angular=(0, 0, 0)))

    def disconnect(self) -> None:
        if not self.enabled:
            return
        self.p.disconnect()


def draw_landmarks_on_image(image: np.ndarray, mp_draw, results, mp_hands) -> None:
    if not results.multi_hand_landmarks:
        return
    for hand_landmarks in results.multi_hand_landmarks:
        mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)


def is_thumb_up(hand_landmarks, handedness_label: str) -> bool:
    # Thumb is up if it is extended and other four fingers mostly folded
    # Heuristic: thumb tip farther from wrist than its MCP, and x-direction consistency by handedness
    tip = hand_landmarks.landmark[4]
    mcp = hand_landmarks.landmark[2]
    wrist = hand_landmarks.landmark[0]
    # vertical extension
    thumb_extended = abs(tip.y - wrist.y) < abs(mcp.y - wrist.y)
    # horizontal consistent: right hand thumb to right (x larger), left hand thumb to left (x smaller)
    if handedness_label.lower() == "right":
        horiz_ok = tip.x > mcp.x
    else:
        horiz_ok = tip.x < mcp.x
    return thumb_extended and horiz_ok


def count_fingers_up(hand_landmarks, handedness_label: str) -> Tuple[int, bool, List[int]]:
    # Indices: tips [4,8,12,16,20], PIP joints [3,6,10,14,18]
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    landmarks = hand_landmarks.landmark

    # For non-thumb fingers, up if tip.y < pip.y (image origin top-left)
    fingers_up_flags = []
    for tip_idx, pip_idx in zip(tips[1:], pips[1:]):
        fingers_up_flags.append(1 if landmarks[tip_idx].y < landmarks[pip_idx].y else 0)

    # Thumb special handling
    thumb_up_flag = 1 if is_thumb_up(hand_landmarks, handedness_label) else 0

    return sum(fingers_up_flags), bool(thumb_up_flag), [thumb_up_flag] + fingers_up_flags


def gesture_to_command(num_up: int, thumb_up: bool) -> str | None:
    # Mapping assumption (in order provided by user):
    # 1 -> back, 2 -> down, 3 -> flip, 4 -> front, 5 -> left, thumbs up -> right, fist (0) -> up
    if thumb_up and num_up == 0:
        return "right"  # thumbs up
    if num_up == 0 and not thumb_up:
        return "up"     # fist
    if num_up == 1:
        return "back"
    if num_up == 2:
        return "down"
    if num_up == 3:
        return "flip"
    if num_up == 4:
        return "front"
    if num_up >= 5:
        return "left"
    return None


def label_to_velocity(label: str, speed: float) -> Velocity:
    L = label.lower()
    if L == "front":
        return Velocity(linear=(0, speed, 0))
    if L == "back":
        return Velocity(linear=(0, -speed, 0))
    if L == "left":
        return Velocity(linear=(-speed, 0, 0))
    if L == "right":
        return Velocity(linear=(speed, 0, 0))
    if L == "up":
        return Velocity(linear=(0, 0, speed))
    if L == "down":
        return Velocity(linear=(0, 0, -speed))
    return Velocity(linear=(0, 0, 0))


def main() -> None:
    mp = try_import_mediapipe()
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Could not open camera")
        return

    sim = DroneSim()
    speed = 10.0
    last_label: str | None = None
    last_action_time = 0.0

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            label = None
            if results.multi_hand_landmarks and results.multi_handedness:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness_label = results.multi_handedness[0].classification[0].label  # 'Left' or 'Right'
                num_up, thumb_up, _flags = count_fingers_up(hand_landmarks, handedness_label)
                label = gesture_to_command(num_up, thumb_up)
                draw_landmarks_on_image(frame, mp_draw, results, mp_hands)
                cv2.putText(frame, f"hand: {handedness_label} fingers:{num_up} thumb:{int(thumb_up)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            else:
                cv2.putText(frame, "no hand", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

            now = time.time()
            if label:
                cv2.putText(frame, f"cmd: {label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # Debounce to avoid spamming flip and excessive velocity updates
                if label != last_label or (now - last_action_time) > 0.5:
                    if label == "flip":
                        sim.flip()
                    elif label == "up" and last_label != "up":
                        sim.apply(label_to_velocity(label, speed))
                    else:
                        sim.apply(label_to_velocity(label, speed))
                    last_label = label
                    last_action_time = now
            else:
                # Slow down gradually when no command
                sim.stop()

            cv2.putText(frame, f"speed: {speed:.0f}  [+/- to change]", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Gesture Drone", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('+') or key == ord('='):
                speed = min(50.0, speed + 1.0)
            elif key == ord('-'):
                speed = max(1.0, speed - 1.0)

    cap.release()
    cv2.destroyAllWindows()
    sim.disconnect()


if __name__ == "__main__":
    main()


