from __future__ import annotations

from pathlib import Path
from typing import Optional

import whisper


class WhisperTranscriber:
    def __init__(self, model_size: str = "base") -> None:
        # Default to base for speed; user can switch to "medium" if desired
        self.model = whisper.load_model(model_size)

    def transcribe_file(self, file_path: Path) -> Optional[str]:
        result = self.model.transcribe(str(file_path), language="en")
        text = result.get("text")
        return text.strip().lower() if text else None


