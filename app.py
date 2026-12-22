"""FastAPI web server for the YouTube Chatbot using LangChain & Groq."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from dotenv import set_key
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from chatbot import (
    DEFAULT_GROQ_MODELS,
    YouTubeChatbot,
    format_timestamp,
    list_groq_models,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

app = FastAPI(title="YouTube Chatbot (LangChain + Groq)")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

bot = YouTubeChatbot()


class LoadVideoRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    video_id: str
    question: str
    model: Optional[str] = None


class ResetRequest(BaseModel):
    video_id: str


class ConfigRequest(BaseModel):
    api_key: str
    model: Optional[str] = None
    save_to_env: bool = False


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/status")
async def get_status() -> dict:
    api_key = bot.get_api_key()
    models = list(DEFAULT_GROQ_MODELS)
    key_valid = False
    key_error: Optional[str] = None

    if api_key:
        try:
            models = list_groq_models(api_key)
            key_valid = True
        except Exception as exc:
            key_error = str(exc)

    default_model = bot.default_model if bot.default_model in models else models[0]
    return {
        "has_api_key": bool(api_key),
        "key_valid": key_valid,
        "key_preview": _mask_key(api_key),
        "key_error": key_error,
        "models": models,
        "default_model": default_model,
    }


@app.post("/api/config")
async def save_config(payload: ConfigRequest) -> dict:
    api_key = payload.api_key.strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")

    try:
        models = list_groq_models(api_key)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not verify API key with Groq: {exc}",
        ) from exc

    bot.set_api_key(api_key)
    chosen_model = (
        payload.model
        if payload.model and payload.model in models
        else (bot.default_model if bot.default_model in models else models[0])
    )
    bot.default_model = chosen_model

    saved_to_file = False
    if payload.save_to_env:
        if not ENV_PATH.exists():
            ENV_PATH.write_text("", encoding="utf-8")
        set_key(str(ENV_PATH), "GROQ_API_KEY", api_key)
        set_key(str(ENV_PATH), "GROQ_MODEL", chosen_model)
        saved_to_file = True

    return {
        "ok": True,
        "key_preview": _mask_key(api_key),
        "models": models,
        "default_model": chosen_model,
        "saved_to_env": saved_to_file,
    }


@app.post("/api/load")
async def load_video(payload: LoadVideoRequest) -> dict:
    try:
        session = bot.load_video(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc

    transcript_preview = [
        {
            "timestamp": format_timestamp(seg["start"]),
            "start_seconds": int(seg["start"]),
            "text": seg["text"],
        }
        for seg in session.segments
    ]
    return {
        "video": session.to_summary_dict(),
        "transcript": transcript_preview,
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict:
    try:
        result = bot.ask(
            video_id=payload.video_id,
            question=payload.question,
            model=payload.model,
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "invalid_api_key" in msg.lower() or "Invalid API Key" in msg:
            raise HTTPException(
                status_code=401,
                detail="Groq rejected the API key. Double-check your key in API Settings.",
            ) from exc
        if "429" in msg or "rate" in msg.lower():
            raise HTTPException(
                status_code=429,
                detail="Groq rate limit reached. Wait a few seconds and try again, or switch to a smaller model.",
            ) from exc
        if "decommissioned" in msg.lower() or "model_not_found" in msg.lower():
            raise HTTPException(
                status_code=400,
                detail="Selected Groq model is unavailable. Pick another model from the dropdown.",
            ) from exc
        raise HTTPException(status_code=500, detail=f"LLM error: {msg}") from exc


@app.post("/api/reset")
async def reset_chat(payload: ResetRequest) -> dict:
    try:
        bot.reset_history(payload.video_id)
        return {"ok": True}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
