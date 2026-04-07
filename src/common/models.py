from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class FrameInfo(BaseModel):
    index: int = Field(ge=0)
    timestamp: float = Field(ge=0)
    path: str


class TimeSpan(BaseModel):
    start_time: float = Field(ge=0, description="Start timestamp in seconds.")
    end_time: float = Field(ge=0, description="End timestamp in seconds.")


class TranscriptSegment(TimeSpan):
    segment_id: int = Field(ge=0)
    text: str


class KeyframeResult(BaseModel):
    strategy: str
    clip_indices: List[int] = Field(default_factory=list)
    dino_indices: List[int] = Field(default_factory=list)
    selected_indices: List[int] = Field(default_factory=list)


class Step(BaseModel):
    id: str
    title: str
    description: str
    start_time: float = Field(ge=0)
    end_time: float = Field(ge=0)
    warnings: List[str] = Field(default_factory=list)


class Chapter(TimeSpan):
    id: str
    title: str
    summary: str
    step_ids: List[str] = Field(default_factory=list)


class Workflow(BaseModel):
    video_id: str
    chapters: List[Chapter] = Field(default_factory=list)
    steps: List[Step] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
