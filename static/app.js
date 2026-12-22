const state = {
  videoId: null,
  transcript: [],
  hasApiKey: false,
  busy: false,
};

const el = {
  loadForm: document.getElementById("loadForm"),
  urlInput: document.getElementById("urlInput"),
  loadBtn: document.getElementById("loadBtn"),
  modelSelect: document.getElementById("modelSelect"),
  apiKeyBtn: document.getElementById("apiKeyBtn"),
  apiStatusDot: document.getElementById("apiStatusDot"),
  apiKeyBtnLabel: document.getElementById("apiKeyBtnLabel"),
  toast: document.getElementById("toast"),
  toastMessage: document.getElementById("toastMessage"),
  toastClose: document.getElementById("toastClose"),
  playerPlaceholder: document.getElementById("playerPlaceholder"),
  ytPlayer: document.getElementById("ytPlayer"),
  videoMeta: document.getElementById("videoMeta"),
  videoTitle: document.getElementById("videoTitle"),
  videoAuthor: document.getElementById("videoAuthor"),
  metaDuration: document.getElementById("metaDuration"),
  metaLanguage: document.getElementById("metaLanguage"),
  metaWords: document.getElementById("metaWords"),
  metaChunks: document.getElementById("metaChunks"),
  transcriptCount: document.getElementById("transcriptCount"),
  transcriptSearch: document.getElementById("transcriptSearch"),
  transcriptList: document.getElementById("transcriptList"),
  chatSubtitle: document.getElementById("chatSubtitle"),
  chatMessages: document.getElementById("chatMessages"),
  chatWelcome: document.getElementById("chatWelcome"),
  chatForm: document.getElementById("chatForm"),
  questionInput: document.getElementById("questionInput"),
  sendBtn: document.getElementById("sendBtn"),
  resetBtn: document.getElementById("resetBtn"),
  apiModal: document.getElementById("apiModal"),
  closeModalBtn: document.getElementById("closeModalBtn"),
  cancelModalBtn: document.getElementById("cancelModalBtn"),
  apiKeyForm: document.getElementById("apiKeyForm"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  toggleKeyVisibility: document.getElementById("toggleKeyVisibility"),
  currentKeyInfo: document.getElementById("currentKeyInfo"),
  saveToEnvCheckbox: document.getElementById("saveToEnvCheckbox"),
  apiModalError: document.getElementById("apiModalError"),
  saveApiKeyBtn: document.getElementById("saveApiKeyBtn"),
};

function showToast(message, type = "info") {
  el.toast.className = `toast ${type}`;
  el.toastMessage.textContent = message;
  el.toast.classList.remove("hidden");
}

function hideToast() {
  el.toast.classList.add("hidden");
}

function setButtonLoading(button, loading) {
  button.disabled = loading;
  const spinner = button.querySelector(".spinner");
  if (spinner) spinner.classList.toggle("hidden", !loading);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function timestampToSeconds(ts) {
  const parts = ts.split(":").map((n) => parseInt(n, 10));
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  return 0;
}

function seekVideo(seconds) {
  if (!state.videoId) return;
  const sec = Math.max(0, Math.floor(seconds));
  el.ytPlayer.src = `https://www.youtube.com/embed/${state.videoId}?start=${sec}&autoplay=1&rel=0`;
}

function renderInlineMarkdown(escaped) {
  return escaped
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>")
    .replace(/\[(\d{1,2}:\d{2}(?::\d{2})?)\]/g, (_match, ts) => {
      const sec = timestampToSeconds(ts);
      return `<button type="button" class="ts-badge" data-seek="${sec}" title="Jump to ${ts}">${ts}</button>`;
    });
}

function renderMarkdown(rawText) {
  const escaped = escapeHtml(rawText);
  const codeBlocks = [];
  const withPlaceholders = escaped.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, (_m, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `%%CODE_BLOCK_${idx}%%`;
  });

  const lines = withPlaceholders.split("\n");
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) {
      html.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      html.push("</ol>");
      inOl = false;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeLists();
      continue;
    }

    if (line.startsWith("%%CODE_BLOCK_") && line.endsWith("%%")) {
      closeLists();
      const idx = parseInt(line.replace(/\D/g, ""), 10);
      html.push(codeBlocks[idx] || "");
      continue;
    }

    const ulMatch = line.match(/^[-*]\s+(.*)$/);
    if (ulMatch) {
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        html.push("<ul>");
        inUl = true;
      }
      html.push(`<li>${renderInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }

    const olMatch = line.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        html.push("<ol>");
        inOl = true;
      }
      html.push(`<li>${renderInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }

    closeLists();
    html.push(`<p>${renderInlineMarkdown(line)}</p>`);
  }

  closeLists();
  return html.join("");
}

function populateModels(models, selected) {
  el.modelSelect.innerHTML = "";
  for (const model of models) {
    const opt = document.createElement("option");
    opt.value = model;
    opt.textContent = model;
    if (model === selected) opt.selected = true;
    el.modelSelect.appendChild(opt);
  }
}

function updateApiBadge(data) {
  state.hasApiKey = Boolean(data.has_api_key && data.key_valid);
  if (state.hasApiKey) {
    el.apiStatusDot.className = "status-dot connected";
    el.apiKeyBtnLabel.textContent = "API Ready";
    el.currentKeyInfo.textContent = `Current key: ${data.key_preview} (verified with Groq)`;
  } else if (data.has_api_key && data.key_error) {
    el.apiStatusDot.className = "status-dot missing";
    el.apiKeyBtnLabel.textContent = "Fix Key";
    el.currentKeyInfo.textContent = `Key issue: ${data.key_error}`;
  } else {
    el.apiStatusDot.className = "status-dot missing";
    el.apiKeyBtnLabel.textContent = "Add API Key";
    el.currentKeyInfo.textContent = "No Groq API key configured yet.";
  }
}

async function fetchStatus() {
  try {
    const resp = await fetch("/api/status");
    const data = await resp.json();
    populateModels(data.models || [], data.default_model);
    updateApiBadge(data);
    if (!state.hasApiKey) {
      showToast(
        "Welcome! Click 'Add API Key' in the top-right to paste your free Groq API key.",
        "info"
      );
    }
  } catch (err) {
    showToast(`Could not reach backend server: ${err.message}`, "error");
  }
}

function renderTranscript(filterText = "") {
  const query = filterText.trim().toLowerCase();
  const filtered = query
    ? state.transcript.filter((item) => item.text.toLowerCase().includes(query))
    : state.transcript;

  el.transcriptCount.textContent = `${filtered.length} line${filtered.length === 1 ? "" : "s"}`;

  if (!filtered.length) {
    el.transcriptList.innerHTML = `<div class="empty-subtle">No matching transcript lines found.</div>`;
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const seg of filtered) {
    const row = document.createElement("div");
    row.className = "transcript-item";
    row.dataset.seek = seg.start_seconds;
    row.innerHTML = `
      <span class="ts-badge">${escapeHtml(seg.timestamp)}</span>
      <span>${escapeHtml(seg.text)}</span>
    `;
    row.addEventListener("click", () => seekVideo(seg.start_seconds));
    fragment.appendChild(row);
  }
  el.transcriptList.innerHTML = "";
  el.transcriptList.appendChild(fragment);
}

function setChatEnabled(enabled) {
  el.questionInput.disabled = !enabled;
  el.sendBtn.disabled = !enabled;
  el.resetBtn.disabled = !enabled;
  el.transcriptSearch.disabled = !enabled;
  el.questionInput.placeholder = enabled
    ? "Ask a question about this video... (Enter to send, Shift+Enter for newline)"
    : "Load a video first to start chatting...";
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.disabled = !enabled;
  });
}

function appendMessage(role, content, meta = {}) {
  if (el.chatWelcome) {
    el.chatWelcome.classList.add("hidden");
  }

  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (role === "assistant") {
    bubble.innerHTML = renderMarkdown(content);
  } else {
    bubble.textContent = content;
  }
  wrapper.appendChild(bubble);

  if (role === "assistant" && meta.model) {
    const metaRow = document.createElement("div");
    metaRow.className = "msg-meta";
    metaRow.textContent = meta.model;
    wrapper.appendChild(metaRow);
  }

  if (role === "assistant" && Array.isArray(meta.sources) && meta.sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";
    const summary = document.createElement("summary");
    summary.textContent = `View ${meta.sources.length} retrieved transcript excerpts`;
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "sources-list";
    for (const src of meta.sources) {
      const card = document.createElement("div");
      card.className = "source-item";
      card.innerHTML = `
        <button type="button" class="ts-badge" data-seek="${src.start_seconds}">${escapeHtml(src.timestamp)}</button>
        <div style="margin-top:4px">${escapeHtml(src.excerpt)}</div>
      `;
      list.appendChild(card);
    }
    details.appendChild(list);
    wrapper.appendChild(details);
  }

  el.chatMessages.appendChild(wrapper);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  return wrapper;
}

function appendTypingIndicator() {
  if (el.chatWelcome) {
    el.chatWelcome.classList.add("hidden");
  }
  const wrapper = document.createElement("div");
  wrapper.className = "msg assistant";
  wrapper.innerHTML = `
    <div class="msg-bubble">
      <div class="typing-dots"><span></span><span></span><span></span></div>
    </div>
  `;
  el.chatMessages.appendChild(wrapper);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  return wrapper;
}

async function handleLoadVideo(event) {
  event.preventDefault();
  const url = el.urlInput.value.trim();
  if (!url) {
    showToast("Please paste a YouTube video URL first.", "error");
    return;
  }

  hideToast();
  setButtonLoading(el.loadBtn, true);
  try {
    const resp = await fetch("/api/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Failed to load video.");
    }

    const { video, transcript } = data;
    state.videoId = video.video_id;
    state.transcript = transcript;

    // Show video player
    el.playerPlaceholder.classList.add("hidden");
    el.ytPlayer.src = `https://www.youtube.com/embed/${video.video_id}?rel=0`;
    el.ytPlayer.classList.remove("hidden");

    // Metadata
    el.videoTitle.textContent = video.title;
    el.videoAuthor.textContent = video.author;
    el.metaDuration.textContent = video.duration_formatted;
    el.metaLanguage.textContent = `Lang: ${video.language}`;
    el.metaWords.textContent = `${video.word_count.toLocaleString()} words`;
    el.metaChunks.textContent = `${video.chunk_count} chunks`;
    el.videoMeta.classList.remove("hidden");

    el.transcriptSearch.value = "";
    renderTranscript();

    // Reset chat view for the newly loaded video
    el.chatMessages.querySelectorAll(".msg").forEach((m) => m.remove());
    el.chatWelcome.classList.remove("hidden");
    el.chatSubtitle.textContent = `Indexed ${video.chunk_count} transcript chunks · Ready to chat`;
    setChatEnabled(true);

    showToast(`Loaded "${video.title}"! Ask anything below.`, "success");
    if (!state.hasApiKey) {
      openApiModal();
    } else {
      el.questionInput.focus();
    }
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    setButtonLoading(el.loadBtn, false);
  }
}

async function sendQuestion(question) {
  if (!state.videoId || state.busy) return;
  const trimmed = question.trim();
  if (!trimmed) return;

  if (!state.hasApiKey) {
    openApiModal();
    return;
  }

  hideToast();
  state.busy = true;
  el.sendBtn.disabled = true;
  el.questionInput.value = "";
  autoGrowTextarea();

  appendMessage("user", trimmed);
  const typing = appendTypingIndicator();

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: state.videoId,
        question: trimmed,
        model: el.modelSelect.value,
      }),
    });
    const data = await resp.json();
    typing.remove();

    if (!resp.ok) {
      throw new Error(data.detail || "Something went wrong while generating an answer.");
    }

    appendMessage("assistant", data.answer, {
      model: data.model,
      sources: data.sources,
    });
  } catch (err) {
    typing.remove();
    appendMessage("assistant", `**Error:** ${err.message}`);
    showToast(err.message, "error");
  } finally {
    state.busy = false;
    el.sendBtn.disabled = false;
    el.questionInput.focus();
  }
}

async function handleResetChat() {
  if (!state.videoId) return;
  try {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: state.videoId }),
    });
    el.chatMessages.querySelectorAll(".msg").forEach((m) => m.remove());
    el.chatWelcome.classList.remove("hidden");
    showToast("Chat history cleared.", "info");
  } catch (err) {
    showToast(`Could not clear chat: ${err.message}`, "error");
  }
}

function openApiModal() {
  el.apiModalError.classList.add("hidden");
  el.apiModal.classList.remove("hidden");
  el.apiKeyInput.focus();
}

function closeApiModal() {
  el.apiModal.classList.add("hidden");
}

async function handleSaveApiKey(event) {
  event.preventDefault();
  const apiKey = el.apiKeyInput.value.trim();
  if (!apiKey) {
    el.apiModalError.textContent = "Please paste your Groq API key (starts with gsk_).";
    el.apiModalError.classList.remove("hidden");
    return;
  }

  el.apiModalError.classList.add("hidden");
  setButtonLoading(el.saveApiKeyBtn, true);

  try {
    const resp = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        api_key: apiKey,
        model: el.modelSelect.value,
        save_to_env: el.saveToEnvCheckbox.checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Could not verify Groq API key.");
    }

    populateModels(data.models, data.default_model);
    updateApiBadge({
      has_api_key: true,
      key_valid: true,
      key_preview: data.key_preview,
    });
    el.apiKeyInput.value = "";
    closeApiModal();
    showToast(
      data.saved_to_env
        ? "Groq API key verified and saved to .env!"
        : "Groq API key verified for this session!",
      "success"
    );
  } catch (err) {
    el.apiModalError.textContent = err.message;
    el.apiModalError.classList.remove("hidden");
  } finally {
    setButtonLoading(el.saveApiKeyBtn, false);
  }
}

function autoGrowTextarea() {
  el.questionInput.style.height = "auto";
  el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 130)}px`;
}

// Event bindings
el.loadForm.addEventListener("submit", handleLoadVideo);
el.toastClose.addEventListener("click", hideToast);
el.transcriptSearch.addEventListener("input", (e) => renderTranscript(e.target.value));
el.resetBtn.addEventListener("click", handleResetChat);

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(el.questionInput.value);
});

el.questionInput.addEventListener("input", autoGrowTextarea);
el.questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion(el.questionInput.value);
  }
});

// Clickable timestamp buttons inside chat messages and sources
el.chatMessages.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-seek]");
  if (btn) {
    seekVideo(parseInt(btn.dataset.seek, 10));
  }
});

// Quick starter prompt chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    sendQuestion(chip.dataset.prompt);
  });
});

// Modal events
el.apiKeyBtn.addEventListener("click", openApiModal);
el.closeModalBtn.addEventListener("click", closeApiModal);
el.cancelModalBtn.addEventListener("click", closeApiModal);
el.apiModal.addEventListener("click", (e) => {
  if (e.target === el.apiModal) closeApiModal();
});
el.apiKeyForm.addEventListener("submit", handleSaveApiKey);

el.toggleKeyVisibility.addEventListener("click", () => {
  const isPassword = el.apiKeyInput.type === "password";
  el.apiKeyInput.type = isPassword ? "text" : "password";
  el.toggleKeyVisibility.textContent = isPassword ? "Hide" : "Show";
});

// Init
fetchStatus();
