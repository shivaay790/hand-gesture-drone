from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

try:
    import pybullet as p
    import pybullet_data
except Exception:  # pragma: no cover
    p = None  # type: ignore
    pybullet_data = None  # type: ignore


@dataclass
class Velocity:
    linear: Tuple[float, float, float]
    angular: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class DroneSim:
    def __init__(self) -> None:
        if p is None:
            raise RuntimeError("PyBullet is not available in this environment")
        # Use DIRECT and render frames offscreen for streaming to frontend
        print("[DroneSim] Connecting to PyBullet (DIRECT)")
        self.cid = p.connect(p.DIRECT)
        if pybullet_data is not None:
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")
        self.drone = p.loadURDF("r2d2.urdf", [0, 0, 0])
        print("[DroneSim] Initialized")

    def render(self, width: int = 640, height: int = 480) -> "np.ndarray":
        import numpy as np
        # Simple camera pose looking at the origin
        print(f"[DroneSim] Rendering frame {width}x{height}")
        view = p.computeViewMatrix(cameraEyePosition=[2, 2, 2], cameraTargetPosition=[0, 0, 0], cameraUpVector=[0, 0, 1])
        aspect = float(width) / float(height)
        proj = p.computeProjectionMatrixFOV(fov=60, aspect=aspect, nearVal=0.1, farVal=100)
        img = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)
        rgba = np.reshape(img[2], (height, width, 4))
        rgb = rgba[:, :, :3]
        return rgb.astype("uint8")

    def apply(self, velocity: Velocity) -> None:
        print(f"[DroneSim] Applying velocity linear={velocity.linear} angular={velocity.angular}")
        p.resetBaseVelocity(self.drone, linearVelocity=velocity.linear, angularVelocity=velocity.angular)
        p.stepSimulation()

    def flip(self, angular_speed: float = 10.0, steps: int = 4, hz: int = 240) -> None:
        print(f"[DroneSim] Flip start angular_speed={angular_speed} steps={steps} hz={hz}")
        for _ in range(steps):
            self.apply(Velocity(linear=(0, 0, 0), angular=(angular_speed, 0, 0)))
            time.sleep(1 / hz)
        self.apply(Velocity(linear=(0, 0, 0), angular=(0, 0, 0)))
        print("[DroneSim] Flip end")

    def stop(self) -> None:
        print("[DroneSim] Stop")
        self.apply(Velocity(linear=(0, 0, 0), angular=(0, 0, 0)))

    def disconnect(self) -> None:
        if p is not None:
            print("[DroneSim] Disconnect")
            p.disconnect()


def label_to_velocity(label: str, speed: float) -> Velocity:
    label = label.lower()
    if "front" in label:
        return Velocity(linear=(0, speed, 0))
    if "back" in label:
        return Velocity(linear=(0, -speed, 0))
    if "left" in label:
        return Velocity(linear=(-speed, 0, 0))
    if "right" in label:
        return Velocity(linear=(speed, 0, 0))
    if "up" in label:
        return Velocity(linear=(0, 0, speed))
    if "down" in label:
        return Velocity(linear=(0, 0, -speed))
    return Velocity(linear=(0, 0, 0))


