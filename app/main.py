import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.toy_ai import ToyAI
from app.characters import CHARACTERS
from app.settings import Settings

# One engine (model client + motor control) shared by all chat sessions.
toy_ai = ToyAI(settings=Settings.load())


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await toy_ai.shutdown()


app = FastAPI(lifespan=lifespan)
router = APIRouter(prefix="/api")


class CreateChatRequest(BaseModel):
    character: Optional[str] = None


class CharacterRequest(BaseModel):
    character: str


class ChatRequest(BaseModel):
    chat_id: str
    message: str
    model: Optional[str] = None
    phone_motor: bool = False   # client executes motor tool calls over its own BLE
    device: Optional[str] = None  # toy family the client drives: None/classic or "lovespouse"


class SettingsRequest(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None  # "" or "auto" = auto-detect the loaded model


class ChatResponse(BaseModel):
    response: str
    commands: list[str] = []


def _get_session(chat_id: str):
    try:
        return toy_ai.get_session(chat_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


def _character_error(e):
    raise HTTPException(status_code=400, detail=str(e))


# ------------------------------------------------------------------ chat sessions

@router.post("/chats")
async def create_chat(req: CreateChatRequest):
    try:
        session = toy_ai.create_chat(req.character)
    except KeyError as e:
        _character_error(e)
    return {"chat": session.info()}


@router.get("/chats")
async def list_chats():
    return {"chats": [s.info() for s in toy_ai.list_chats()],
            "active": toy_ai.active_chat_id}


@router.get("/chats/{chat_id}")
async def get_chat(chat_id: str):
    session = _get_session(chat_id)
    return {"chat": session.info(), "messages": session.history(toy_ai.actions + toy_ai.lovespouse_actions)}


@router.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str):
    try:
        toy_ai.delete_chat(chat_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"ok": True, "active": toy_ai.active_chat_id}


@router.post("/chats/{chat_id}/character")
async def set_chat_character(chat_id: str, req: CharacterRequest):
    session = _get_session(chat_id)
    try:
        session.set_character(req.character)
    except KeyError as e:
        _character_error(e)
    return {"chat": session.info()}


@router.post("/chats/{chat_id}/reset")
async def reset_chat(chat_id: str):
    session = _get_session(chat_id)
    toy_ai.reset_chat(chat_id)
    return {"ok": True}


# ------------------------------------------------------------------------ chat

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    session = _get_session(request.chat_id)
    try:
        text, commands = "", []
        async for ev in toy_ai.chat_stream(request.chat_id, request.message, request.model,
                                           phone_motor=request.phone_motor,
                                           device=request.device):
            if ev["type"] == "text":
                text += ev["content"]
            elif ev["type"] == "tool":
                commands.extend(ev["commands"])
        return ChatResponse(response=text, commands=commands)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    _get_session(request.chat_id)  # 404 early, before the stream starts

    async def event_generator():
        try:
            async for ev in toy_ai.chat_stream(request.chat_id, request.message, request.model,
                                           phone_motor=request.phone_motor,
                                           device=request.device):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ------------------------------------------------------------------- misc

@router.get("/characters")
async def list_characters():
    return {"characters": [{"id": c.id, "name": c.name, "description": c.description,
                            "avatar": c.avatar, "greeting": c.greeting}
                           for c in CHARACTERS.values()]}


@router.get("/settings")
async def get_settings():
    s = toy_ai.settings
    return {"base_url": s.base_url, "api_key": s.api_key, "model": s.model}


@router.put("/settings")
async def update_settings(req: SettingsRequest):
    if req.base_url is not None:
        url = req.base_url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="base_url must start with http:// or https://")
        toy_ai.settings.base_url = url
    if req.api_key is not None:
        toy_ai.settings.api_key = req.api_key.strip()
    if req.model is not None:
        m = req.model.strip()
        toy_ai.settings.model = None if m in ("", "auto") else m
    toy_ai.apply_settings()
    toy_ai.settings.save()
    return {"ok": True, "base_url": toy_ai.settings.base_url,
            "api_key": toy_ai.settings.api_key, "model": toy_ai.settings.model}


@router.get("/health")
async def health():
    """Live check against whatever backend is configured (llama.cpp, LM Studio, ...)."""
    try:
        models = await toy_ai.list_models()
        loaded = await toy_ai.detect_loaded_model()
        return {"ok": True, "base_url": toy_ai.base_url, "model": loaded,
                "model_count": len(models)}
    except Exception as e:
        return {"ok": False, "base_url": toy_ai.base_url, "error": str(e)}


@router.get("/models")
async def models():
    try:
        available = await toy_ai.list_models()
        loaded = await toy_ai.detect_loaded_model()
        return {"models": available, "loaded": loaded, "selected": toy_ai.model}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Cannot reach model server at {toy_ai.base_url}: {e}")


@router.post("/stop")
async def stop():
    """Emergency stop: cancels any running pattern and turns the motor off."""
    return {"result": await toy_ai.emergency_stop()}


@router.get("/commands")
async def commands():
    """Log of every shell command actually run, including pattern steps."""
    return {"commands": list(toy_ai.command_log)}


# ------------------------------------------------------------------- dashboard

class MotorRequest(BaseModel):
    action: str


class TimelineStep(BaseModel):
    action: str
    ms: float


class TimelineRequest(BaseModel):
    steps: list[TimelineStep]


@router.post("/motor")
async def motor(req: MotorRequest):
    """Fire a single motor action (speed1/2/3, off, pattern4..pattern9)."""
    try:
        result = await toy_ai.run_action(req.action)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e.args[0]))
    return {"ok": True, "result": result}


@router.post("/motor/timeline")
async def motor_timeline(req: TimelineRequest):
    """Play back a drawn sequence of {action, ms} steps once, then stop."""
    try:
        info = await toy_ai.run_timeline([{"action": s.action, "ms": s.ms} for s in req.steps])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, **info}


@router.get("/motor/state")
async def motor_state():
    return toy_ai.motor_state()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

app.include_router(router)

# Serve character art (yae_miko.png, sparkle.png, chocola.png) so the Android
# app can resolve avatar URLs against the backend alone. The web frontend
# keeps its own copies under ToyController/public.
from pathlib import Path
from fastapi.staticfiles import StaticFiles

_PUBLIC = Path(__file__).resolve().parents[1] / "public"
if _PUBLIC.is_dir():
    app.mount("/", StaticFiles(directory=_PUBLIC, html=False), name="public")