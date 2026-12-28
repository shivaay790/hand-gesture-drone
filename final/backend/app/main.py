from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, UploadFile, File, Response
from starlette.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from .model import GestureClassifier
from .schemas import ClassifyRequest, ClassifyResponse, CommandRequest, CommandResponse
from .drone import DroneSim, label_to_velocity
from .voice import WhisperTranscriber


app = FastAPI(title="Gesture Drone Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_PATH = Path(__file__).resolve().parents[2] / "model1.keras"

classifier: Optional[GestureClassifier] = None
drone: Optional[DroneSim] = None
voice: Optional[WhisperTranscriber] = None


@app.on_event("startup")
def startup() -> None:
    global classifier, drone, voice
    print("[Startup] Loading classifier from", MODEL_PATH)
    classifier = GestureClassifier(MODEL_PATH)
    try:
        print("[Startup] Initializing drone sim")
        drone = DroneSim()
    except Exception:
        print("[Startup] Drone sim unavailable", flush=True)
        drone = None
    print("[Startup] Loading whisper model (base)")
    voice = WhisperTranscriber(model_size="base")


@app.on_event("shutdown")
def shutdown() -> None:
    if drone is not None:
        print("[Shutdown] Disconnecting drone")
        drone.disconnect()


@app.get("/health")
def health() -> dict:
    ok = classifier is not None
    sim = drone is not None
    return {"status": "ok" if ok else "init", "sim": sim}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    assert classifier is not None
    print(f"[Classify] handedness={req.handedness}")
    landmarks = np.array([[lm.x, lm.y] for lm in req.landmarks], dtype=np.float32)
    label, conf, logits = classifier.predict(req.handedness, landmarks)
    print(f"[Classify] -> {label} ({conf:.2f})")
    return ClassifyResponse(label=label, confidence=conf, logits=logits)


@app.post("/command", response_model=CommandResponse)
def command(req: CommandRequest) -> CommandResponse:
    print(f"[Command] label={req.label} speed={req.speed}")
    vel = label_to_velocity(req.label, req.speed)
    applied = False
    if drone is not None:
        if "flip" in req.label.lower():
            drone.flip()
            applied = True
        else:
            drone.apply(vel)
            applied = True
    print(f"[Command] applied={applied}")
    return CommandResponse(status="ok", applied=applied, label=req.label, speed=req.speed)


@app.post("/voice", response_model=CommandResponse)
async def voice_command(file: UploadFile = File(...), speed: float = 10.0) -> CommandResponse:
    # Accept a wav file, transcribe, parse for a known label and speed
    global voice
    text: Optional[str] = None
    if voice is not None:
        tmp_path = Path("/tmp/voice_cmd.wav")
        data = await file.read()
        tmp_path.write_bytes(data)
        print("[Voice] transcribing file", tmp_path)
        text = voice.transcribe_file(tmp_path)
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    label = ""
    if text:
        lower = text.lower()
        print("[Voice] text:", lower)
        for candidate in ["front", "back", "left", "right", "up", "down", "flip"]:
            if candidate in lower:
                label = candidate
                break
        # parse speed like: "speed 15" or "at 15"
        import re

        m = re.search(r"(speed|at)\s+(\d{1,2})", lower)
        if m:
            speed = float(m.group(2))

    if not label:
        return CommandResponse(status=text or "no speech", applied=False, label="", speed=speed)

    return command(CommandRequest(label=label, speed=speed))


def _encode_jpeg(arr: "np.ndarray") -> bytes:
    from PIL import Image
    import io

    image = Image.fromarray(arr)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


@app.get("/sim/frame")
def sim_frame(width: int = 640, height: int = 480) -> Response:
    assert drone is not None
    print(f"[SimFrame] {width}x{height}")
    frame = drone.render(width, height)
    jpg = _encode_jpeg(frame)
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/sim/stream")
def sim_stream(width: int = 640, height: int = 480) -> StreamingResponse:
    assert drone is not None
    print(f"[SimStream] start {width}x{height}")

    def frame_generator():
        boundary = b"--frame"  # noqa: F841
        while True:
            frame = drone.render(width, height)
            jpg = _encode_jpeg(frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            import time as _time
            _time.sleep(1 / 20.0)  # ~20 FPS throttle

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


