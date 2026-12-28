Gesture Drone (Hand + Voice)

Backend (FastAPI)
- Path: `final/backend`
- Install: `python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt`
- Run: `uvicorn app.main:app --host 0.0.0.0 --port 8000`

Frontend (Vite + React)
- Path: `final/frontend`
- Install: `npm i`
- Copy `final/hand_landmarker.task` to `final/frontend/public/hand_landmarker.task`
- Run: `npm run dev`

Flow
- Frontend captures camera, detects landmarks with MediaPipe, calls `/classify`, and sends `/command` with chosen speed.
- Voice button records 2s audio and posts to `/voice?speed=...`. Backend transcribes (Whisper) and applies the command.

Notes
- If PyBullet is not available, backend still serves classify/voice but won’t apply simulation.
- Ensure `model1.keras` is at `final/model1.keras`.

cd final\frontend
npm run dev

cd final\backend


