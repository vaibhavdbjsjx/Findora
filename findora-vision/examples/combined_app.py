"""One FastAPI app with BOTH Findora Vision and Findora Memory (for Kavya's backend).

    pip install -e ../findora-memory -e .        (from the findora-vision folder)
    uvicorn examples.combined_app:app --port 8000

Then:  http://localhost:8000/docs   — /vision/* and /memory/* in one place.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from findora_memory.api import create_memory_router
from findora_memory.contracts import DetectionEvent as MemoryEvent
from findora_memory.service import MemoryService
from findora_vision.api import VisionService, create_vision_router
from findora_vision.config import VisionConfig
from findora_vision.sinks import CallbackSink, JsonlSink, MultiSink
from findora_vision.config import resolve_path

memory = MemoryService()
cfg = VisionConfig.load()
cfg.memory.enabled = False  # events go straight into the memory service below (no HTTP hop)
vision = VisionService(
    cfg,
    sink=MultiSink([
        JsonlSink(resolve_path(cfg.memory.jsonl_path)),
        CallbackSink(lambda ev: memory.ingest(MemoryEvent.model_validate(ev.model_dump()))),
    ]),
)

app = FastAPI(title="FindoraAI backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(create_memory_router(memory))
app.include_router(create_vision_router(vision))


@app.get("/")
def root():
    return {"service": "FindoraAI", "vision": "/vision/health", "memory": "/memory/health", "docs": "/docs"}
