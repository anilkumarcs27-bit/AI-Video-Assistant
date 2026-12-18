import html
import os
import time
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import DOWNLOAD_DIR, process_input
from core.transcriber import transcribe_all, transcribe_youtube_gemini
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

try:
    from markdown_it import MarkdownIt
    _md = MarkdownIt("commonmark", {"html": False, "breaks": True})
except ImportError:
    _md = None

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS (Graphite Dark Ramp · Studio Editorial) ─────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-deep: #0f0f10;
    --bg: #141415;
    --card: #19191b;
    --raised: #232325;
    --border: rgba(237, 237, 237, 0.08);
    --border-strong: rgba(237, 237, 237, 0.14);
    --text: #ededed;
    --text-secondary: #a1a1a6;
    --text-muted: #85858b;
    --accent: #e09f3e;
    --positive: #4cc38a;
    --negative: #e5484d;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ── Base Surfaces & Typography ── */
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
    -webkit-font-smoothing: antialiased;
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1360px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--bg-deep) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: var(--text-secondary);
}

.brand-mark {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
}

.brand-glyph {
    width: 18px;
    height: 18px;
    color: var(--accent);
    flex-shrink: 0;
}

.brand-name {
    font-family: 'Inter', sans-serif;
    font-size: 16px;
    font-weight: 600;
    line-height: 1.2;
    letter-spacing: -0.01em;
    color: var(--text);
}

.brand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    line-height: 16px;
    color: var(--text-muted);
    margin-top: 4px;
}

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 500;
    line-height: 16px;
    letter-spacing: 0.01em;
    color: var(--text-muted);
    margin: 16px 0 8px 0;
}

/* ── Page Header ── */
.page-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    line-height: 16px;
    letter-spacing: 0.01em;
    color: var(--text-muted);
    margin-bottom: 8px;
}

.page-title {
    font-family: 'Inter', sans-serif;
    font-size: clamp(28px, 3vw, 34px);
    font-weight: 500;
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 0;
}

.page-sub {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    line-height: 20px;
    color: var(--text-secondary);
    margin-top: 8px;
    max-width: 38rem;
}

/* ── Cards & Panels ── */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 16px;
    transition: border-color 150ms var(--ease);
}

.card:hover {
    border-color: var(--border-strong);
}

.card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 500;
    line-height: 16px;
    letter-spacing: 0.01em;
}

.card-header svg {
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    color: var(--text-muted);
}

.session-title {
    font-family: 'Inter', sans-serif;
    font-size: 24px;
    font-weight: 500;
    line-height: 1.25;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 0;
}

.card-content {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    line-height: 22px;
    color: var(--text-secondary);
}

.card-content strong {
    color: var(--text);
    font-weight: 500;
}

.card-content p {
    margin: 0 0 8px 0;
}

.card-content p:last-child {
    margin-bottom: 0;
}

.card-content ul, .card-content ol {
    padding-left: 20px;
    margin: 4px 0 8px 0;
}

.card-content li {
    margin-bottom: 6px;
}

.card-content li:last-child {
    margin-bottom: 0;
}

/* ── Empty State Feature Grid ── */
.empty-shell {
    padding: 24px 0 8px 0;
}

.empty-headline {
    font-family: 'Inter', sans-serif;
    font-size: 28px;
    font-weight: 500;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 0 0 8px 0;
}

.empty-lead {
    font-family: 'Inter', sans-serif;
    font-size: 15px;
    line-height: 22px;
    color: var(--text-secondary);
    max-width: 36rem;
    margin: 0 0 24px 0;
}

.step-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    height: 100%;
}

.step-index {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    line-height: 16px;
    color: var(--accent);
    margin-bottom: 8px;
}

.step-heading {
    font-family: 'Inter', sans-serif;
    font-size: 15px;
    font-weight: 500;
    line-height: 20px;
    color: var(--text);
    margin-bottom: 6px;
}

.step-copy {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    line-height: 20px;
    color: var(--text-muted);
}

/* ── Inputs & Controls ── */
.stTextInput label,
.stSelectbox label,
.stFileUploader label {
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}

.stTextInput > div > div > input,
.stSelectbox > div > div {
    background-color: var(--raised) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    transition: border-color 150ms var(--ease) !important;
}

.stTextInput > div > div > input::placeholder {
    color: var(--text-muted) !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: none !important;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: var(--raised) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 8px !important;
    padding: 12px !important;
}

/* Primary button: off-white from graphite ramp with dark text */
.stButton > button,
.stFormSubmitButton > button {
    background-color: var(--text) !important;
    color: var(--bg-deep) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 8px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    line-height: 20px !important;
    padding: 8px 16px !important;
    min-height: 40px !important;
    transition: background-color 150ms var(--ease), transform 120ms var(--ease) !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #ffffff !important;
    color: var(--bg-deep) !important;
}

.stButton > button:active,
.stFormSubmitButton > button:active {
    transform: scale(0.98) !important;
}

/* Secondary button */
.stButton > button[kind="secondary"] {
    background-color: var(--raised) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    box-shadow: none !important;
}

.stButton > button[kind="secondary"]:hover {
    background-color: #2c2c30 !important;
    border-color: var(--border-strong) !important;
}

/* ── Sidebar Pipeline Status Ledger ── */
.status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 36px;
    padding: 0 12px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 4px;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: var(--text-secondary);
}

.status-row.is-active {
    background: var(--raised);
    border-color: var(--border-strong);
    color: var(--text);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
}

.status-left {
    display: flex;
    align-items: center;
    gap: 8px;
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active  { background: var(--accent); }
.dot-done    { background: var(--positive); }
.dot-pending { background: rgba(237, 237, 237, 0.22); }

.status-state {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-muted);
}

.status-row.is-active .status-state {
    color: var(--accent);
}

/* ── Transcript Box & Expander ── */
[data-testid="stExpander"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: var(--text) !important;
}

.transcript-box {
    background: var(--bg-deep);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    line-height: 20px;
    max-height: 320px;
    overflow-y: auto;
    color: var(--text-secondary);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Chat Workspace ── */
.chat-heading {
    font-family: 'Inter', sans-serif;
    font-size: 18px;
    font-weight: 500;
    line-height: 24px;
    letter-spacing: -0.01em;
    color: var(--text);
    margin: 0 0 12px 0;
}

.chat-container {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    max-height: 440px;
    overflow-y: auto;
    margin-bottom: 12px;
}

.chat-msg {
    margin-bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.chat-msg:last-child {
    margin-bottom: 0;
}

.chat-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    color: var(--text-muted);
}

.user-label { color: var(--accent); }
.bot-label  { color: var(--text-muted); }

.chat-bubble {
    padding: 12px 16px;
    border-radius: 8px;
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    line-height: 21px;
    max-width: 85%;
    color: var(--text);
}

.chat-bubble p { margin: 0 0 6px 0; }
.chat-bubble p:last-child { margin-bottom: 0; }

.user-bubble {
    background: var(--raised);
    border: 1px solid var(--border-strong);
    align-self: flex-end;
}

.bot-bubble {
    background: var(--bg-deep);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    align-self: flex-start;
}

/* ── Dividers & Native Feedback ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 20px 0 !important;
}

.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--text) !important; }
[data-testid="stMarkdownContainer"] p { color: inherit; }

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: rgba(237, 237, 237, 0.14); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(237, 237, 237, 0.25); }
</style>
""", unsafe_allow_html=True)

# ─── Icons (16px, stroke 1.5) ───────────────────────────────────────────────────
_ICONS = {
    "waveform": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h2l3-7 4 14 4-10 3 6 2-3h2"/></svg>',
    "doc":      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/></svg>',
    "check":    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg>',
    "flag":     '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>',
    "help":     '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "title":    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7V4h16v3"/><path d="M9 20h6"/><path d="M12 4v16"/></svg>',
    "chat":     '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
}

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────
PIPELINE_STEPS = [
    ("audio",      "Audio processing"),
    ("transcript", "Transcription"),
    ("title",      "Title generation"),
    ("summary",    "Summarisation"),
    ("extract",    "Extraction"),
    ("rag",        "Vector indexing"),
]


def step_status(steps: dict, key: str) -> tuple[str, str, str]:
    s = steps.get(key, "pending")
    if s == "active":
        return "dot-active", "is-active", "Running"
    if s == "done":
        return "dot-done", "", "Done"
    return "dot-pending", "", "Queued"


def render_step_bar(label: str, key: str):
    dot_cls, row_cls, state_txt = step_status(st.session_state.pipeline_steps, key)
    st.markdown(f"""
    <div class="status-row {row_cls}">
        <div class="status-left">
            <div class="status-dot {dot_cls}"></div>
            <span>{label}</span>
        </div>
        <span class="status-state">{state_txt}</span>
    </div>""", unsafe_allow_html=True)


def render_pipeline_status(placeholder):
    with placeholder.container():
        st.markdown('<div class="section-label">Pipeline status</div>', unsafe_allow_html=True)
        for step, label in PIPELINE_STEPS:
            render_step_bar(label, step)


def render_markdown_html(text: str) -> str:
    if not text:
        return ""
    if _md is not None:
        return _md.render(text)
    return html.escape(text).replace("\n", "<br>")


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="brand-mark">
        <span class="brand-glyph">{_ICONS['waveform']}</span>
        <span class="brand-name">AI Video Assistant</span>
    </div>
    <div class="brand-sub">Meeting &amp; lecture notes</div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="section-label">Source</div>', unsafe_allow_html=True)
    source = st.text_input("YouTube URL or file path", placeholder="https://youtu.be/... or /path/to/video.mp4")
    uploaded_file = st.file_uploader(
        "Upload audio or video",
        type=["mp4", "mp3", "wav", "m4a", "mkv", "webm", "ogg", "flac"],
        help="Recommended on cloud hosting if YouTube blocks datacenter downloads.",
    )

    language = st.selectbox("Spoken language", ["english", "hinglish"], index=0)

    run_btn = st.button("Analyse", use_container_width=True)

    sidebar_status_placeholder = st.empty()
    if st.session_state.pipeline_done or st.session_state.pipeline_steps:
        render_pipeline_status(sidebar_status_placeholder)

# ─── Main Area ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-eyebrow">Transcript · Summary · Q&amp;A</div>
<h1 class="page-title">AI Video Assistant</h1>
<div class="page-sub">Turn recorded meetings, lectures, or YouTube videos into structured notes and a searchable transcript.</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip() and uploaded_file is None:
        st.error("Please enter a YouTube URL, file path, or upload an audio/video file.")
    else:
        resolved_source = source.strip()
        if not resolved_source and uploaded_file is not None:
            os.makedirs(DOWNLOAD_DIR, exist_ok=True)
            upload_path = os.path.join(DOWNLOAD_DIR, os.path.basename(uploaded_file.name))
            with open(upload_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            resolved_source = upload_path

        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {k: "pending" for k, _ in PIPELINE_STEPS}
        render_pipeline_status(sidebar_status_placeholder)

        progress_placeholder = st.empty()

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state
            render_pipeline_status(sidebar_status_placeholder)

        try:
            with progress_placeholder.container():
                st.info("Running analysis — live progress is shown in the sidebar.")

            update_step("audio", "active")
            try:
                chunks = process_input(resolved_source)
                update_step("audio", "done")

                update_step("transcript", "active")
                transcript = transcribe_all(chunks, language)
                update_step("transcript", "done")
            except Exception as audio_err:
                if resolved_source.startswith(("http://", "https://")):
                    update_step("audio", "done")
                    update_step("transcript", "active")
                    with progress_placeholder.container():
                        st.info("Direct YouTube download blocked — switching to cloud transcription fallback.")
                    transcript = transcribe_youtube_gemini(resolved_source, language)
                    update_step("transcript", "done")
                else:
                    raise audio_err

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items  = extract_action_items(transcript)
            decisions     = extract_key_decisions(transcript)
            questions     = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }
            st.session_state.pipeline_done = True
            render_pipeline_status(sidebar_status_placeholder)
            progress_placeholder.success("Analysis complete.")
            time.sleep(0.5)
            progress_placeholder.empty()
            st.rerun()

        except Exception as e:
            for k, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            render_pipeline_status(sidebar_status_placeholder)
            progress_placeholder.error(f"Error: {e}")

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    # Title banner
    st.markdown(f"""
    <div class="card">
        <div class="card-header">{_ICONS['title']}<span>Session title</span></div>
        <h2 class="session-title">{html.escape(str(r['title']))}</h2>
    </div>""", unsafe_allow_html=True)

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")

    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-header">{_ICONS['doc']}<span>Summary</span></div>
            <div class="card-content">{render_markdown_html(r['summary'])}</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        with st.expander("Full transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-header">{_ICONS['check']}<span>Action items</span></div>
            <div class="card-content">{render_markdown_html(r['action_items'])}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-header">{_ICONS['flag']}<span>Key decisions</span></div>
            <div class="card-content">{render_markdown_html(r['key_decisions'])}</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-header">{_ICONS['help']}<span>Open questions</span></div>
            <div class="card-content">{render_markdown_html(r['open_questions'])}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    st.markdown('<h3 class="chat-heading">Ask the transcript</h3>', unsafe_allow_html=True)

    # Chat history display
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-end">
                    <span class="chat-label user-label">You</span>
                    <div class="chat-bubble user-bubble">{html.escape(msg['content'])}</div>
                </div>"""
            else:
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-start">
                    <span class="chat-label bot-label">Assistant</span>
                    <div class="chat-bubble bot-bubble">{render_markdown_html(msg['content'])}</div>
                </div>"""
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="card" style="padding:20px;">
            <div class="card-header" style="margin-bottom:6px;">{_ICONS['chat']}<span>Grounded Q&amp;A</span></div>
            <div class="card-content" style="color:var(--text-muted);">Ask a question about specific points, owners, or decisions from the transcript.</div>
        </div>""", unsafe_allow_html=True)

    # Chat input
    with st.form("chat_form", clear_on_submit=True):
        chat_col1, chat_col2 = st.columns([5, 1], gap="small")
        with chat_col1:
            user_input = st.text_input("Your question", placeholder="What decisions were made?", label_visibility="collapsed")
        with chat_col2:
            send_btn = st.form_submit_button("Send", use_container_width=True)

    if send_btn and user_input.strip():
        q = user_input.strip()
        try:
            with st.spinner("Searching transcript…"):
                answer = ask_question(r["rag_chain"], q)
            st.session_state.chat_history.append({"role": "user", "content": q})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()
        except Exception as e:
            st.error(f"Chat error: {e}")

    if st.session_state.chat_history:
        if st.button("Clear chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    # Empty state
    st.markdown("""
    <div class="empty-shell">
        <h2 class="empty-headline">Ready to process a recording</h2>
        <p class="empty-lead">Add a YouTube link or upload a media file in the sidebar, choose the spoken language, and select Analyse.</p>
    </div>""", unsafe_allow_html=True)

    ec1, ec2, ec3 = st.columns(3, gap="medium")
    with ec1:
        st.markdown("""
        <div class="step-card">
            <div class="step-index">01 · Transcribe</div>
            <div class="step-heading">Speech to text</div>
            <div class="step-copy">Runs Whisper locally for English, Sarvam AI for Hinglish, or Gemini captions fallback for cloud URLs.</div>
        </div>""", unsafe_allow_html=True)
    with ec2:
        st.markdown("""
        <div class="step-card">
            <div class="step-index">02 · Distill</div>
            <div class="step-heading">Notes &amp; takeaways</div>
            <div class="step-copy">Generates a concise title, bullet summary, action items with owners, key decisions, and open questions.</div>
        </div>""", unsafe_allow_html=True)
    with ec3:
        st.markdown("""
        <div class="step-card">
            <div class="step-index">03 · Query</div>
            <div class="step-heading">Transcript Q&amp;A</div>
            <div class="step-copy">Indexes the transcript into a local Chroma store so follow-up answers stay grounded in what was said.</div>
        </div>""", unsafe_allow_html=True)
