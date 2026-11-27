import html
import os
import re
import tempfile
import time

from dotenv import load_dotenv

load_dotenv()  # must run BEFORE core.* imports so API keys exist at import time

import streamlit as st
import streamlit.components.v1 as components

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

# ─── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",  # input lives in the sidebar, so keep it visible
)

# ─── Styles (single accent + neutrals, system font stack, no render-blocking @import)
CSS = """
<style>
:root{
  --bg:#0b0c10; --surface:#12141a; --surface-2:#191c24; --border:#262a35;
  --accent:#7c83ff; --accent-strong:#6366f1;
  --text:#e6e8ee; --text-dim:#b4bac8; --text-muted:#8b93a7;   /* muted >= 4.5:1 on bg */
  --radius:12px;
}
html, body, .stApp{
  background:var(--bg) !important; color:var(--text);
  font-family:Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
.stApp{ background-image:radial-gradient(ellipse 70% 40% at 50% -10%, rgba(99,102,241,.14), transparent) !important; }

/* Hide only the noise; keep the header so the sidebar toggle still works */
/* Hide ONLY deploy/menu/footer. Never hide stToolbar: the sidebar expand button lives inside it. */
footer, #MainMenu, .stDeployButton, [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"]{ display:none !important; }
header[data-testid="stHeader"]{ background:transparent !important; }

/* Sidebar open/close buttons: always visible and readable on the dark background
   (covers old and new Streamlit test-ids) */
[data-testid="stToolbar"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button{
  visibility:visible !important; opacity:1 !important; color:var(--text) !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{
  z-index:999999 !important; }

.block-container{ padding:2rem 2rem 4rem !important; max-width:1280px !important; }
[data-testid="stSidebar"]{ background:var(--surface) !important; border-right:1px solid var(--border); }

h1,h2,h3,h4{ color:var(--text) !important; letter-spacing:-.02em; }
p, li, label, .stMarkdown{ color:var(--text-dim); }
label{ font-size:.82rem !important; }

/* Hero */
.eyebrow{ font-size:.78rem; font-weight:600; letter-spacing:.16em; text-transform:uppercase; color:var(--accent); margin-bottom:.4rem; }
.hero-title{ font-size:clamp(2rem,4.5vw,3.2rem); font-weight:800; line-height:1.1; letter-spacing:-.03em; margin:0 0 .6rem; color:var(--text); }
.hero-sub{ font-size:1rem; color:var(--text-muted); line-height:1.6; max-width:620px; margin-bottom:1.2rem; }

/* Title banner */
.banner{ border:1px solid var(--border); border-left:3px solid var(--accent); background:var(--surface);
         border-radius:var(--radius); padding:1.1rem 1.4rem; margin-bottom:1.25rem; }
.banner small{ display:block; font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; color:var(--text-muted); margin-bottom:.3rem; }
.banner div{ font-size:clamp(1.15rem,2.6vw,1.6rem); font-weight:700; color:var(--text); line-height:1.3; }

/* Bordered containers = real cards that actually contain their content */
[data-testid="stVerticalBlockBorderWrapper"]{ background:var(--surface); border-color:var(--border) !important; border-radius:var(--radius) !important; }
[data-testid="stVerticalBlockBorderWrapper"]:hover{ border-color:#363b4a !important; }

/* Stat tiles */
.stat{ text-align:center; padding:.2rem 0; }
.stat b{ display:block; font-size:1.5rem; color:var(--text); font-weight:700; }
.stat span{ font-size:.75rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:.08em; }

/* Inputs */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div{
  background:var(--surface-2) !important; border-color:var(--border) !important; color:var(--text) !important; border-radius:8px !important; }
.stTextInput input:focus, .stTextArea textarea:focus{ border-color:var(--accent) !important; box-shadow:0 0 0 3px rgba(124,131,255,.25) !important; }

/* Buttons: primary = filled accent, everything else = quiet outline */
button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:var(--accent-strong) !important; border:none !important; color:#fff !important; font-weight:600 !important; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover{ background:#575ae0 !important; }
button[kind="secondary"], [data-testid="stBaseButton-secondary"]{
  background:var(--surface-2) !important; border:1px solid var(--border) !important; color:var(--text-dim) !important; }
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover{ border-color:var(--accent) !important; color:var(--text) !important; }
button:focus-visible{ outline:2px solid var(--accent) !important; outline-offset:2px; }

/* Chat */
[data-testid="stChatMessage"]{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); }

/* Landing steps */
.step-n{ width:28px; height:28px; border-radius:8px; display:inline-flex; align-items:center; justify-content:center;
         background:rgba(124,131,255,.15); color:var(--accent); font-weight:700; font-size:.85rem; margin-bottom:.5rem; }

::selection{ background:rgba(124,131,255,.35); color:#fff; }
::-webkit-scrollbar{ width:6px; height:6px; } ::-webkit-scrollbar-thumb{ background:var(--border); border-radius:8px; }

/* ── Overflow safety: no sideways scrolling on phones ── */
html, body, .stApp{ overflow-x:hidden; }
[data-testid="stMarkdownContainer"], [data-testid="stText"]{ overflow-wrap:anywhere; }
[data-testid="stText"]{ white-space:pre-wrap; }
pre, code{ white-space:pre-wrap !important; word-break:break-word; }
img, video, iframe{ max-width:100%; }
/* zero-height helper iframe (sidebar auto-close script) should take no space */
[data-testid="stElementContainer"]:has(iframe[height="0"]), .element-container:has(iframe[height="0"]){ display:none; }

/* ── Tablet ── */
@media (max-width:1024px){
  .block-container{ padding:1.5rem 1.25rem 4rem !important; }
}
/* ── Phone ── */
@media (max-width:768px){
  .block-container{ padding:1rem .75rem 6rem !important; }   /* room for the sticky chat input */
  .hero-sub{ font-size:.92rem; margin-bottom:.8rem; }
  .banner{ padding:.9rem 1rem; }
  .stat b{ font-size:1.25rem; }
  /* 16px inputs stop iOS Safari auto-zoom; 44px touch targets */
  .stTextInput input, .stTextArea textarea, [data-testid="stChatInput"] textarea, [data-baseweb="select"] *{ font-size:16px !important; }
  .stButton button, .stDownloadButton button{ min-height:44px; }
  /* stacked insight cards: let them size to content instead of fixed 380px */
  [class*="st-key-ins_"]{ height:auto !important; max-height:340px; overflow-y:auto; }
  .st-key-tx{ height:60vh !important; }
}
/* ── Small phone: stack every column; stat tiles go 2x2 ── */
@media (max-width:640px){
  [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; row-gap:.75rem; }
  [data-testid="stColumn"], [data-testid="column"]{ min-width:100% !important; flex:1 1 100% !important; }
  .st-key-stats [data-testid="stColumn"], .st-key-stats [data-testid="column"]{
    min-width:calc(50% - .5rem) !important; flex:1 1 calc(50% - .5rem) !important; }
}
@media (max-width:380px){ .hero-title{ font-size:1.75rem; } }
@media (prefers-reduced-motion:reduce){ *{ animation:none !important; transition:none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ─── Session state ──────────────────────────────────────────────────────────────
DEFAULTS = {"result": None, "chat_history": [], "suggested": None}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

LANGUAGES = {"english": "English (Whisper, local)", "hinglish": "Hinglish → English (Sarvam AI)"}
VIEWS = ["Summary", "Insights", "Transcript", "Chat"]
SUGGESTIONS = [
    "What were the main decisions?",
    "Who are the key stakeholders?",
    "What are the next steps?",
    "What problems were discussed?",
]


# ─── Helpers ────────────────────────────────────────────────────────────────────
def md(text: str) -> str:
    """Escape $ so currency isn't rendered as LaTeX."""
    return (text or "").replace("$", r"\$")


def card_title(icon: str, title: str):
    st.markdown(f":material/{icon}: **{title}**")


def queue_question(q: str):
    st.session_state.suggested = q


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = [] if isinstance(v, list) else v
    st.session_state.pop("view", None)


def read_time(words: int) -> str:
    mins = max(1, round(words / 200))
    return f"{mins} min"


# ─── Sidebar: input ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### :material/movie: AI Video")
    st.caption("Meeting intelligence")
    st.divider()

    mode = st.radio("Source", ["YouTube / URL", "Upload file", "Local path"], label_visibility="collapsed")

    source, upload = "", None
    if mode == "YouTube / URL":
        source = st.text_input("Video URL", placeholder="https://youtube.com/watch?v=…").strip()
        valid = bool(re.match(r"^https?://\S+$", source))
        if source and not valid:
            st.caption(":red[Enter a valid http(s) link.]")
    elif mode == "Upload file":
        upload = st.file_uploader("Audio or video", type=["mp4", "mkv", "mov", "webm", "mp3", "wav", "m4a", "ogg"])
        valid = upload is not None
    else:
        source = st.text_input("File path", placeholder="C:/path/to/video.mp4").strip()
        valid = bool(source) and os.path.exists(source)
        if source and not valid:
            st.caption(":red[File not found on this machine.]")

    language = st.selectbox("Transcription language", list(LANGUAGES), format_func=LANGUAGES.get)

    run_btn = st.button("Analyse video", type="primary", icon=":material/bolt:",
                        use_container_width=True, disabled=not valid)

    if st.session_state.result:
        r_ = st.session_state.result
        st.divider()
        st.caption("EXPORT")
        st.download_button("Summary (.md)", f"# {r_['title']}\n\n{r_['summary']}",
                           file_name="summary.md", icon=":material/download:", use_container_width=True)
        st.download_button("Transcript (.txt)", r_["transcript"],
                           file_name="transcript.txt", icon=":material/download:", use_container_width=True)
        st.button("New analysis", icon=":material/refresh:", use_container_width=True, on_click=reset_all)

# ─── Hero ───────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="eyebrow">AI-powered meeting intelligence</div>'
    '<h1 class="hero-title">AI Video Assistant</h1>'
    '<p class="hero-sub">Transcribe, summarise, extract insights and chat with your recordings.</p>',
    unsafe_allow_html=True,
)

# ─── Pipeline (live status) ─────────────────────────────────────────────────────
if run_btn:
    reset_all()
    tmp_path = None
    # On phones the sidebar overlays the page: collapse it so progress and results are visible.
    try:
        components.html("""<script>
          try {
            const w = window.parent;
            if (w.innerWidth <= 768) {
              const el = w.document.querySelector('[data-testid="stSidebarCollapseButton"]');
              const btn = el && (el.tagName === 'BUTTON' ? el : el.querySelector('button'));
              if (btn) btn.click();
            }
          } catch (e) {}
        </script>""", height=0)
    except Exception:
        pass
    t0 = time.perf_counter()
    with st.status("Starting analysis…", expanded=True) as status:
        try:
            if upload is not None:
                suffix = os.path.splitext(upload.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(upload.getbuffer())
                    tmp_path = f.name
                source = tmp_path

            st.write(":material/graphic_eq: Processing audio…")
            chunks = process_input(source)

            st.write(":material/subtitles: Transcribing…")
            transcript = transcribe_all(chunks, language)

            st.write(":material/label: Generating title…")
            title = generate_title(transcript)

            st.write(":material/summarize: Summarising…")
            summary = summarize(transcript)

            st.write(":material/search: Extracting action items, decisions, questions…")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)

            st.write(":material/psychology: Building RAG index…")
            rag_chain = build_rag_chain(transcript)

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
                "elapsed": time.perf_counter() - t0,
                "language": language,
            }
            status.update(label="Analysis complete", state="complete", expanded=False)
            st.toast("Analysis complete", icon=":material/check_circle:")
        except Exception as e:
            status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Something went wrong: {e}")
            st.caption("Check the source, your API keys, and try again.")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

# ─── Results ────────────────────────────────────────────────────────────────────
r = st.session_state.result
if r:
    st.markdown(
        f'<div class="banner"><small>Session title</small><div>{html.escape(r["title"])}</div></div>',
        unsafe_allow_html=True,
    )

    words = len(r["transcript"].split())
    with st.container(key="stats"):
        s1, s2, s3, s4 = st.columns(4)
        for col, (val, lab) in zip(
            (s1, s2, s3, s4),
            [(f"{words:,}", "Words"), (read_time(words), "Read time"),
             (r["language"].title(), "Language"), (f"{r['elapsed']:.0f}s", "Processed in")],
        ):
            with col, st.container(border=True):
                st.markdown(f'<div class="stat"><b>{html.escape(val)}</b><span>{lab}</span></div>', unsafe_allow_html=True)

    st.write("")
    if hasattr(st, "pills"):
        view = st.pills("View", VIEWS, default="Summary", key="view", label_visibility="collapsed") or "Summary"
    else:
        view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")

    # ── Summary ──
    if view == "Summary":
        with st.container(border=True):
            card_title("summarize", "Meeting summary")
            st.markdown(md(r["summary"]) or "_No summary generated._")

    # ── Insights ──
    elif view == "Insights":
        c1, c2, c3 = st.columns(3, gap="medium")
        for col, icon, title, key in (
            (c1, "task_alt", "Action items", "action_items"),
            (c2, "key", "Key decisions", "key_decisions"),
            (c3, "help", "Open questions", "open_questions"),
        ):
            with col, st.container(border=True, height=380, key=f"ins_{key}"):
                card_title(icon, title)
                content = (r[key] or "").strip()
                st.markdown(md(content) if content else f"_No {title.lower()} found._")

    # ── Transcript ──
    elif view == "Transcript":
        q = st.text_input("Search transcript", placeholder="Filter sentences by keyword…", icon=":material/search:")
        text = r["transcript"]
        if q.strip():
            sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
            hits = [s for s in sentences if q.lower() in s.lower()]
            st.caption(f"{len(hits)} matching sentence(s)")
            text = "\n\n".join(hits) or "No matches."
        with st.container(border=True, height=460, key="tx"):
            st.text(text)  # st.text = no HTML/markdown injection

    # ── Chat ──
    else:
        if not st.session_state.chat_history:
            st.caption("Try asking:")
            cols = st.columns(len(SUGGESTIONS))
            for i, (col, s) in enumerate(zip(cols, SUGGESTIONS)):
                col.button(s, key=f"sugg_{i}", use_container_width=True, on_click=queue_question, args=(s,))

        typed = st.chat_input("Ask anything about this recording…")
        question = typed or st.session_state.pop("suggested", None)
        if question and question.strip():
            st.session_state.chat_history.append({"role": "user", "content": question.strip()})
            try:
                with st.spinner("Thinking…"):
                    answer = ask_question(r["rag_chain"], question.strip())
            except Exception as e:
                answer = f"Sorry, I couldn't answer that: {e}"
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

        for m in st.session_state.chat_history:
            with st.chat_message(m["role"]):
                st.markdown(md(m["content"]))  # real markdown, safe from HTML injection

        if st.session_state.chat_history:
            st.button("Clear chat", icon=":material/delete:", on_click=lambda: st.session_state.update(chat_history=[]))

# ─── Landing state ──────────────────────────────────────────────────────────────
else:
    if not run_btn:
        with st.container(border=True):
            st.markdown("#### Ready to analyse")
            st.markdown("Add a **YouTube link**, **upload a file**, or give a **local path** in the sidebar, "
                        "choose a language, and press **Analyse video**.")

        st.write("")
        st.caption("HOW IT WORKS")
        cols = st.columns(3, gap="medium")
        steps = [
            ("1", "Provide a source", "Paste a link or upload a video or audio file."),
            ("2", "AI processing", "Audio → transcript → summary → insights → RAG index."),
            ("3", "Explore and chat", "Read the results, export them, and ask follow-up questions."),
        ]
        for col, (n, t, d) in zip(cols, steps):
            with col, st.container(border=True):
                st.markdown(f'<div class="step-n">{n}</div>', unsafe_allow_html=True)
                st.markdown(f"**{t}**")
                st.caption(d)