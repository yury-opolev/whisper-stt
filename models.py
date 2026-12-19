"""HTTP contract DTOs (the wire shape Cortex's RemoteSpeechToText depends on)."""
from pydantic import BaseModel


class TranscribeResponse(BaseModel):
    text: str


class Token(BaseModel):
    text: str
    startMs: int
    endMs: int


class DetailedResponse(BaseModel):
    text: str
    tokens: list[Token] = []


class InfoResponse(BaseModel):
    version: str
    modelId: str
    device: str
    modelLoaded: bool = True
    loadError: str | None = None
    busy: bool = False
    queueDepth: int = 0
    inferenceAgeSeconds: float | None = None
    fatalError: str | None = None
    backend: str = "transformers"
    modelRevision: str | None = None
    computeType: str | None = None
    decoding: dict | None = None
