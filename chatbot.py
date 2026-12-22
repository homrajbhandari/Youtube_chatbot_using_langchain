"""Core YouTube RAG chatbot logic built with LangChain and Groq."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests
from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ConfigDict, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

load_dotenv()

DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

EXCLUDED_MODEL_KEYWORDS = (
    "whisper",
    "guard",
    "safeguard",
    "tts",
    "orpheus",
    "playai",
    "embed",
    "moderation",
)

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
TIMESTAMP_MARKER_PATTERN = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")


def extract_video_id(url_or_id: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    value = (url_or_id or "").strip()
    if not value:
        raise ValueError("Please enter a YouTube video URL or video ID.")

    if VIDEO_ID_PATTERN.match(value):
        return value

    if not value.startswith(("http://", "https://")):
        value = "https://" + value

    parsed = urlparse(value)
    host = parsed.netloc.lower().replace("www.", "").replace("m.", "")

    video_id: Optional[str] = None
    if host == "youtu.be":
        path_parts = [p for p in parsed.path.split("/") if p]
        video_id = path_parts[0] if path_parts else None
    elif host in ("youtube.com", "youtube-nocookie.com", "music.youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live", "v"):
                video_id = parts[1]

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise ValueError(
            "Could not find a valid YouTube video ID. "
            "Paste a link like https://www.youtube.com/watch?v=VIDEO_ID or https://youtu.be/VIDEO_ID."
        )

    return video_id


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def timestamp_to_seconds(ts: str) -> int:
    """Convert MM:SS or HH:MM:SS string into total seconds."""
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def fetch_video_metadata(video_id: str) -> dict[str, str]:
    """Fetch public video title and channel name via YouTube oEmbed (no API key needed)."""
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": canonical_url, "format": "json"},
            timeout=6,
        )
        if resp.ok:
            data = resp.json()
            return {
                "title": data.get("title") or f"YouTube Video ({video_id})",
                "author": data.get("author_name") or "YouTube Creator",
                "thumbnail_url": data.get("thumbnail_url")
                or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
            }
    except requests.RequestException:
        pass

    return {
        "title": f"YouTube Video ({video_id})",
        "author": "YouTube",
        "thumbnail_url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
    }


def _normalize_snippet(item: Any) -> dict[str, Any]:
    """Normalize a transcript snippet from youtube-transcript-api v1.x or v0.x."""
    if isinstance(item, dict):
        text = str(item.get("text", ""))
        start = float(item.get("start", 0.0))
        duration = float(item.get("duration", 0.0))
    else:
        text = str(getattr(item, "text", ""))
        start = float(getattr(item, "start", 0.0))
        duration = float(getattr(item, "duration", 0.0))

    clean_text = " ".join(text.replace("\n", " ").split())
    return {"text": clean_text, "start": start, "duration": duration}


def fetch_transcript_segments(
    video_id: str,
    preferred_languages: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch transcript snippets and language code for a YouTube video."""
    langs = preferred_languages or ["en", "en-US", "en-GB"]
    language_code = "en"

    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)

        selected = None
        try:
            selected = transcript_list.find_transcript(langs)
        except NoTranscriptFound:
            available = list(transcript_list)
            if not available:
                raise
            # Prefer a transcript that can be translated to English
            translatable = [t for t in available if getattr(t, "is_translatable", False)]
            if translatable:
                selected = translatable[0].translate("en")
            else:
                selected = available[0]

        language_code = getattr(selected, "language_code", language_code) or "unknown"
        raw_segments = selected.fetch()
    except AttributeError:
        # Compatibility fallback for older youtube-transcript-api (< 1.0)
        raw_segments = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
    except TranscriptsDisabled as exc:
        raise ValueError(
            "Subtitles/transcripts are disabled for this video by the creator."
        ) from exc
    except NoTranscriptFound as exc:
        raise ValueError(
            "No captions or transcript were found for this video."
        ) from exc
    except Exception as exc:
        msg = str(exc)
        if "Video unavailable" in msg or "private" in msg.lower():
            raise ValueError("This YouTube video is unavailable or private.") from exc
        if "Could not retrieve a transcript" in msg:
            raise ValueError(f"Could not retrieve a transcript: {msg}") from exc
        raise ValueError(f"Failed to load transcript for video {video_id}: {msg}") from exc

    segments = [_normalize_snippet(s) for s in raw_segments]
    segments = [s for s in segments if s["text"]]

    if not segments:
        raise ValueError("The transcript for this video is empty.")

    return segments, language_code


def build_transcript_documents(
    segments: list[dict[str, Any]],
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> list[Document]:
    """Group transcript snippets into timestamped LangChain Documents."""
    # Combine snippets into ~15-second or ~240-char lines prefixed with [MM:SS]
    lines: list[str] = []
    bucket_text: list[str] = []
    bucket_start: Optional[float] = None

    for seg in segments:
        if bucket_start is None:
            bucket_start = seg["start"]
        bucket_text.append(seg["text"])
        joined = " ".join(bucket_text)
        elapsed = seg["start"] - bucket_start
        if len(joined) >= 240 or elapsed >= 20:
            lines.append(f"[{format_timestamp(bucket_start)}] {joined}")
            bucket_text = []
            bucket_start = None

    if bucket_text and bucket_start is not None:
        lines.append(f"[{format_timestamp(bucket_start)}] {' '.join(bucket_text)}")

    full_text = "\n".join(lines)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(full_text)

    documents: list[Document] = []
    last_start_sec = 0
    for idx, chunk in enumerate(chunks):
        match = TIMESTAMP_MARKER_PATTERN.search(chunk)
        if match:
            ts_label = match.group(1)
            start_sec = timestamp_to_seconds(ts_label)
            last_start_sec = start_sec
        else:
            start_sec = last_start_sec
            ts_label = format_timestamp(start_sec)

        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "chunk_index": idx,
                    "start_seconds": start_sec,
                    "timestamp": ts_label,
                },
            )
        )

    return documents


class TFIDFTranscriptRetriever(BaseRetriever):
    """Lightweight local LangChain retriever using TF-IDF cosine similarity."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: List[Document]
    k: int = Field(default=6, ge=1)
    vectorizer: Any = Field(default=None, exclude=True)
    matrix: Any = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        texts = [doc.page_content for doc in self.documents]
        if not texts:
            self.vectorizer = None
            self.matrix = None
            return
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.vectorizer = vec
        self.matrix = vec.fit_transform(texts)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        if not self.documents:
            return []

        if self.vectorizer is None or self.matrix is None or len(self.documents) <= self.k:
            return list(self.documents)

        # Broad overview/summary questions benefit from evenly sampled chunks across the whole video
        q_lower = query.lower()
        is_overview = any(
            kw in q_lower
            for kw in (
                "summarize",
                "summary",
                "overview",
                "main topic",
                "key takeaway",
                "what is this video about",
                "tldr",
                "tl;dr",
                "outline",
                "chapter",
                "timeline",
                "whole video",
            )
        )
        if is_overview:
            indices = np.linspace(
                0,
                len(self.documents) - 1,
                num=min(self.k + 2, len(self.documents)),
                dtype=int,
            )
            seen: list[int] = []
            for idx in indices:
                if int(idx) not in seen:
                    seen.append(int(idx))
            return [self.documents[i] for i in seen]

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        top_indices = np.argsort(scores)[::-1][: self.k]

        # Return selected chunks sorted chronologically so the LLM follows the narrative
        selected = sorted(int(i) for i in top_indices)
        return [self.documents[i] for i in selected]


def _format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def list_groq_models(api_key: str) -> list[str]:
    """Query Groq's API for currently active chat models."""
    key = (api_key or "").strip()
    if not key:
        return list(DEFAULT_GROQ_MODELS)

    resp = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=8,
    )
    if resp.status_code == 401:
        raise ValueError("Invalid Groq API key. Please check your key from console.groq.com/keys.")
    resp.raise_for_status()

    data = resp.json().get("data", [])
    models = []
    for item in data:
        model_id = str(item.get("id", "")).strip()
        if not model_id:
            continue
        if item.get("active") is False:
            continue
        lowered = model_id.lower()
        if any(bad in lowered for bad in EXCLUDED_MODEL_KEYWORDS):
            continue
        models.append(model_id)

    if not models:
        return list(DEFAULT_GROQ_MODELS)

    # Sort preferred defaults to the top while preserving the rest alphabetically
    preferred_order = {m: idx for idx, m in enumerate(DEFAULT_GROQ_MODELS)}
    models.sort(key=lambda m: (preferred_order.get(m, 999), m))
    return models


@dataclass
class VideoSession:
    """In-memory state for a loaded YouTube video."""

    video_id: str
    url: str
    title: str
    author: str
    thumbnail_url: str
    language: str
    segments: list[dict[str, Any]]
    documents: list[Document]
    retriever: TFIDFTranscriptRetriever
    chat_history: list[BaseMessage] = field(default_factory=list)

    @property
    def total_words(self) -> int:
        return sum(len(seg["text"].split()) for seg in self.segments)

    @property
    def duration_seconds(self) -> int:
        if not self.segments:
            return 0
        last = self.segments[-1]
        return int(last["start"] + last["duration"])

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "url": self.url,
            "title": self.title,
            "author": self.author,
            "thumbnail_url": self.thumbnail_url,
            "language": self.language,
            "segment_count": len(self.segments),
            "chunk_count": len(self.documents),
            "word_count": self.total_words,
            "duration_seconds": self.duration_seconds,
            "duration_formatted": format_timestamp(self.duration_seconds),
        }


class YouTubeChatbot:
    """LangChain + Groq RAG chatbot for YouTube video transcripts."""

    SYSTEM_PROMPT = (
        "You are a helpful, concise AI assistant answering questions about a YouTube video.\n"
        "Video title: {video_title}\n"
        "Channel: {video_author}\n\n"
        "Rules:\n"
        "- Rely primarily on the transcript excerpts provided below.\n"
        "- Cite timestamps in square brackets like [02:15] when referring to specific moments.\n"
        "- If the transcript does not contain the answer, say so clearly instead of guessing.\n"
        "- Format answers cleanly with short paragraphs or bullet points when helpful.\n\n"
        "Transcript excerpts:\n{context}"
    )

    def __init__(self, default_model: Optional[str] = None) -> None:
        self.default_model = default_model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODELS[0])
        self._runtime_api_key: Optional[str] = None
        self.sessions: dict[str, VideoSession] = {}

    def get_api_key(self) -> str:
        """Return active Groq API key (runtime override first, then environment)."""
        key = (self._runtime_api_key or os.getenv("GROQ_API_KEY") or "").strip()
        if key == "your_groq_api_key_here":
            return ""
        return key

    def set_api_key(self, api_key: str) -> None:
        cleaned = (api_key or "").strip()
        self._runtime_api_key = cleaned or None
        if cleaned:
            os.environ["GROQ_API_KEY"] = cleaned

    def load_video(self, url_or_id: str) -> VideoSession:
        video_id = extract_video_id(url_or_id)
        metadata = fetch_video_metadata(video_id)
        segments, language = fetch_transcript_segments(video_id)
        documents = build_transcript_documents(segments)
        retriever = TFIDFTranscriptRetriever(documents=documents, k=6)

        session = VideoSession(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            title=metadata["title"],
            author=metadata["author"],
            thumbnail_url=metadata["thumbnail_url"],
            language=language,
            segments=segments,
            documents=documents,
            retriever=retriever,
        )
        self.sessions[video_id] = session
        return session

    def get_session(self, video_id: str) -> VideoSession:
        if video_id not in self.sessions:
            raise KeyError("Video not loaded yet. Please load a YouTube URL first.")
        return self.sessions[video_id]

    def reset_history(self, video_id: str) -> None:
        session = self.get_session(video_id)
        session.chat_history.clear()

    def ask(
        self,
        video_id: str,
        question: str,
        model: Optional[str] = None,
        api_key_override: Optional[str] = None,
    ) -> dict[str, Any]:
        session = self.get_session(video_id)
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Please enter a question.")

        api_key = (api_key_override or self.get_api_key()).strip()
        if not api_key:
            raise ValueError(
                "Missing Groq API key. Open API Settings in the top bar to paste your free key from console.groq.com/keys."
            )

        selected_model = (model or self.default_model or DEFAULT_GROQ_MODELS[0]).strip()
        relevant_docs = session.retriever.invoke(clean_question)
        context = _format_docs(relevant_docs)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{question}"),
            ]
        )
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=selected_model,
            temperature=0.2,
            max_tokens=1024,
        )
        chain = prompt | llm | StrOutputParser()

        # Keep the last 6 exchanges (12 messages) to stay fast and focused
        trimmed_history = session.chat_history[-12:]
        answer = chain.invoke(
            {
                "video_title": session.title,
                "video_author": session.author,
                "context": context,
                "history": trimmed_history,
                "question": clean_question,
            }
        )

        session.chat_history.append(HumanMessage(content=clean_question))
        session.chat_history.append(AIMessage(content=answer))

        sources = [
            {
                "timestamp": doc.metadata["timestamp"],
                "start_seconds": doc.metadata["start_seconds"],
                "excerpt": doc.page_content[:260] + ("..." if len(doc.page_content) > 260 else ""),
            }
            for doc in relevant_docs
        ]

        return {
            "answer": answer,
            "model": selected_model,
            "sources": sources,
        }
