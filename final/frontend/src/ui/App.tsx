import React, { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker, DrawingUtils } from "@mediapipe/tasks-vision";

type Landmark = { x: number; y: number };

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [running, setRunning] = useState(false);
  const [handedness, setHandedness] = useState(1); // 0 left, 1 right
  const [speed, setSpeed] = useState(10);
  const [label, setLabel] = useState("-");
  const streamRef = useRef<HTMLImageElement | null>(null);
  const [streamOk, setStreamOk] = useState(false);
  const pollTimer = useRef<number | null>(null);
  const [status, setStatus] = useState<string>("idle");
  const framesNoLmRef = useRef<number>(0);
  const lastCmdRef = useRef<string | null>(null);
  const lastSentAtRef = useRef<number>(0);
  const [streamStarted, setStreamStarted] = useState(false);

  // Finger heuristic mapping (mirrors gesture_drone_local.py)
  const isThumbUp = (lms: Landmark[], handednessLabel: string): boolean => {
    const tip = lms[4];
    const mcp = lms[2];
    const wrist = lms[0];
    const thumbExtended = Math.abs(tip.y - wrist.y) < Math.abs(mcp.y - wrist.y);
    const horizOk = handednessLabel.toLowerCase() === "right" ? tip.x > mcp.x : tip.x < mcp.x;
    return thumbExtended && horizOk;
  };

  const countFingers = (lms: Landmark[], handednessLabel: string) => {
    const tips = [4, 8, 12, 16, 20];
    const pips = [3, 6, 10, 14, 18];
    const flags = [] as number[];
    for (let i = 1; i < tips.length; i++) {
      flags.push(lms[tips[i]].y < lms[pips[i]].y ? 1 : 0);
    }
    const thumbFlag = isThumbUp(lms, handednessLabel) ? 1 : 0;
    const numUp = flags.reduce((a, b) => a + b, 0);
    return { numUp, thumbUp: !!thumbFlag };
  };

  const gestureToCommand = (numUp: number, thumbUp: boolean): string | null => {
    if (thumbUp && numUp === 0) return "right"; // thumbs up
    if (numUp === 0 && !thumbUp) return "up"; // fist
    if (numUp === 1) return "back";
    if (numUp === 2) return "down";
    if (numUp === 3) return "flip";
    if (numUp === 4) return "front";
    if (numUp >= 5) return "left";
    return null;
  };
  const landmarkerRef = useRef<HandLandmarker | null>(null);

  useEffect(() => {
    const init = async () => {
      console.log("[UI] Initializing MediaPipe tasks");
      const fileset = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      const landmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "/hand_landmarker.task",
        },
        numHands: 1,
        runningMode: "VIDEO",
      });
      landmarkerRef.current = landmarker;
      console.log("[UI] MediaPipe ready");
      // start sim immediately (only once)
      if (streamRef.current && !streamStarted) {
        const url = `${BACKEND_URL}/sim/stream`;
        console.log("[UI] starting stream", url);
        streamRef.current.onerror = () => {
          console.warn("[UI] stream failed; switching to polling /sim/frame");
          setStreamOk(false);
          if (pollTimer.current) window.clearInterval(pollTimer.current);
          pollTimer.current = window.setInterval(() => {
            const t = Date.now();
            const frameUrl = `${BACKEND_URL}/sim/frame?width=640&height=480&_=${t}`;
            if (streamRef.current) streamRef.current.src = frameUrl;
          }, 200);
        };
        streamRef.current.onload = () => {
          if (!streamOk) setStreamOk(true);
        };
        streamRef.current.src = url;
        setStreamStarted(true);
      }
    };
    init();
  }, []);

  const startCamera = async () => {
    console.log("[UI] Requesting camera");
    const media = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    const video = videoRef.current!;
    video.srcObject = media;
    video.onloadedmetadata = () => {
      console.log("[UI] Video metadata", { w: video.videoWidth, h: video.videoHeight });
      setRunning(true);
      setStatus(`camera ${video.videoWidth}x${video.videoHeight}`);
      loop();
    };
    await video.play();
  };

  const stopCamera = () => {
    const video = videoRef.current!;
    const tracks = (video.srcObject as MediaStream)?.getTracks() || [];
    tracks.forEach((t) => t.stop());
    setRunning(false);
  };

  const loop = async () => {
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const drawer = new DrawingUtils(ctx);
    if (!video.videoWidth || !video.videoHeight) {
      requestAnimationFrame(loop);
      return;
    }
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const detect = async () => {
      if (!running || !landmarkerRef.current) return;
      const now = performance.now();
      const result = landmarkerRef.current.detectForVideo(video, now);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      let predLabel = "-";
      if (result.landmarks?.length) {
        const lms = result.landmarks[0];
        drawer.drawConnectors(lms as any, HandLandmarker.HAND_CONNECTIONS, { color: "#00FF00" });
        drawer.drawLandmarks(lms as any, { color: "#FF0000" });
        const landmarks: Landmark[] = lms.map((pt) => ({ x: pt.x, y: pt.y }));
        // Determine handedness if available from result, else use UI selection
        let handednessLabel = handedness === 1 ? "Right" : "Left";
        const anyResult: any = result as any;
        if (anyResult.handednesses && anyResult.handednesses[0] && anyResult.handednesses[0][0]?.categoryName) {
          handednessLabel = anyResult.handednesses[0][0].categoryName;
        }
        const { numUp, thumbUp } = countFingers(landmarks, handednessLabel);
        const cmd = gestureToCommand(numUp, thumbUp);
        setStatus(`hand:${handednessLabel} fingers:${numUp} thumb:${thumbUp ? 1 : 0}`);
        if (cmd) {
          predLabel = cmd;
          setLabel(cmd);
          const nowTs = performance.now();
          if (lastCmdRef.current !== cmd || nowTs - lastSentAtRef.current > 400) {
            try {
              await fetch(`${BACKEND_URL}/command`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ label: cmd, speed }),
              });
            } catch (e) {
              console.warn("command error", e);
            }
            lastCmdRef.current = cmd;
            lastSentAtRef.current = nowTs;
          }
        }
        framesNoLmRef.current = 0;
      }
      else {
        framesNoLmRef.current += 1;
        if (framesNoLmRef.current % 30 === 0) {
          setStatus("no landmarks detected");
        }
      }
      requestAnimationFrame(detect);
    };
    requestAnimationFrame(detect);
  };

  const onVoice = async () => {
    // capture short audio via MediaRecorder
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream);
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = async () => {
      const blob = new Blob(chunks, { type: "audio/webm" });
      const wavBlob = blob; // backend accepts file and runs whisper; we rely on server-side conversion support
      const form = new FormData();
      form.append("file", wavBlob, "voice.webm");
      form.append("speed", String(speed));
      const resp = await fetch(`${BACKEND_URL}/voice?speed=${speed}`, { method: "POST", body: form });
      const data = await resp.json();
      if (data.label) setLabel(`${data.label} (voice)`);
    };
    rec.start();
    setTimeout(() => rec.stop(), 2000);
  };

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", padding: 16 }}>
      <h2>Gesture Drone</h2>
      <div style={{ marginBottom: 8, color: "#555" }}>Status: {status}</div>
      <div style={{ display: "flex", gap: 16 }}>
        <div>
          <video ref={videoRef} style={{ display: "none" }} />
          <canvas ref={canvasRef} style={{ width: 640, height: 480, border: "1px solid #ccc" }} />
          <div style={{ marginTop: 8 }}>Prediction: {label}</div>
          <div style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center" }}>
            <button onClick={running ? stopCamera : startCamera}>{running ? "Stop" : "Start"} Camera</button>
            <label>
              Handedness:
              <select value={handedness} onChange={(e) => setHandedness(Number(e.target.value))}>
                <option value={0}>Left</option>
                <option value={1}>Right</option>
              </select>
            </label>
            <label>
              Speed: {speed}
              <input type="range" min={1} max={30} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
            </label>
            <button onClick={onVoice}>Voice Command</button>
          </div>
        </div>
        <div>
          <div style={{ marginBottom: 8 }}>Simulation</div>
          <img ref={streamRef} alt="simulation" style={{ width: 640, height: 480, border: "1px solid #ccc", objectFit: "cover" }} />
        </div>
      </div>
    </div>
  );
}


