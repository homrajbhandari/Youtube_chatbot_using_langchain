# YouTube Chatbot using LangChain & Groq

An interactive **YouTube Chatbot** built with **LangChain**, **Groq** (free, ultra-fast LLM inference), and a modern **FastAPI** web interface. Paste any YouTube video link, inspect its searchable transcript, and chat with the video using clickable `[MM:SS]` timestamp citations.

## Features
- **Modern Web Interface** (`FastAPI` + clean dark studio UI with embedded YouTube player).
- **Clickable Timestamp Citations**: Jump straight to the exact second in the video from any answer or transcript line.
- **Searchable Transcript Viewer**: Browse and filter the full transcript alongside the player.
- **LangChain RAG Pipeline**:
  - Fetches transcripts with `youtube-transcript-api` (handles English, auto-captions, and translations).
  - Splits into timestamped chunks with `RecursiveCharacterTextSplitter`.
  - Retrieves relevant excerpts locally via a custom LangChain `TFIDFTranscriptRetriever` (zero heavy model downloads, no extra embeddings API key required).
  - Generates grounded answers with conversation memory using `ChatGroq` + LCEL (`prompt | llm | StrOutputParser()`).
- **Live Groq API Key Setup & Model Picker**: Paste and verify your API key directly in the UI, or store it in `.env` (already in `.gitignore`). Automatically fetches active Groq chat models.
- **Notebook Included**: Explore the same pipeline step by step in `chatbot.ipynb`.

## How to Get a Free Groq API Key
1. Visit [console.groq.com/keys](https://console.groq.com/keys) and sign in (Google or GitHub works — no credit card required).
2. Click **Create API Key**, name it (e.g. `youtube-chatbot`), and submit.
3. Copy the generated key (it starts with `gsk_`).
4. Either:
   - Paste it directly into the **Add API Key** dialog in the web interface (with an option to save locally to `.env`), **or**
   - Copy `.env.example` to `.env` and set `GROQ_API_KEY=gsk_...`.

> Keep your API key private. `.env` is listed in `.gitignore` so it won't be committed to Git.

## Installation

```bash
pip install -r requirements.txt
```

## How to Run the Web App

```bash
python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

(Or run with Uvicorn directly: `uvicorn app:app --reload`)

## How to Run the Notebook

```bash
jupyter notebook chatbot.ipynb
```

## Project Structure

```text
Youtube_chatbot_using_langchain/
├── app.py              # FastAPI server & REST API endpoints
├── chatbot.py          # Core LangChain + Groq YouTube RAG pipeline
├── chatbot.ipynb       # Interactive Jupyter Notebook walkthrough
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Protects .env and local caches from git
├── templates/
│   └── index.html      # Web interface markup
├── static/
│   ├── styles.css      # Modern dark responsive styling
│   └── app.js          # Player sync, timestamps, chat, API key modal
└── readme.md
```

## API Endpoints
- `GET /` — Serves the web interface.
- `GET /api/status` — Checks API key status and lists active Groq models.
- `POST /api/config` — Verifies and sets the Groq API key (optionally persists to `.env`).
- `POST /api/load` — Extracts metadata + transcript and indexes the video into LangChain chunks.
- `POST /api/chat` — Answers a question with retrieved transcript excerpts and conversation memory.
- `POST /api/reset` — Clears conversation history for the active video.
