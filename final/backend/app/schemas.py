from typing import List, Optional

from pydantic import BaseModel, Field, confloat, conlist


class Landmark(BaseModel):
    x: confloat(ge=0.0, le=1.0) = Field(..., description="Normalized x coordinate [0,1]")
    y: confloat(ge=0.0, le=1.0) = Field(..., description="Normalized y coordinate [0,1]")


class ClassifyRequest(BaseModel):
    handedness: int = Field(..., description="0 for left, 1 for right")
    landmarks: conlist(Landmark, min_length=21, max_length=21)


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    logits: Optional[List[float]] = None


class CommandRequest(BaseModel):
    label: str = Field(..., description="One of: back, down, flip, front, left, right, up")
    speed: confloat(gt=0.0, le=50.0) = 10.0


class CommandResponse(BaseModel):
    status: str
    applied: bool
    label: str
    speed: float


