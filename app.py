import html
import os
import re
import uuid

import chromadb
import requests
import streamlit as st
from dotenv import load_dotenv
import base64
import io

import pypdfium2 as pdfium
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv()

st.set_page_config(page_title="IntelliDocs AI", page_icon="📄", layout="wide", initial_sidebar_state="collapsed")

GITHUB_URL = "https://github.com/ShrutiSinha2003/intellidocs-ai"

# ---------------------------------------------------------------------------
# Split reader theme: the PDF on the left, the conversation on the right
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');
:root{
  --bg:#F2F1EC; --panel:#FAF9F6; --sheet:#FFFFFF; --ink:#161614; --text:#2B2A26; --muted:#5A5852; --faint:#6E6C65;
  --line:#E0DED6; --line-2:#CFCCC2; --hover:#ECEAE3;
  --red:#C8361C; --red-ink:#A72C16; --red-tint:#FBEAE4; --mark:#FFE9A8; --mark-strong:#FFD86B;
  --ui:"Instrument Sans",-apple-system,"Segoe UI",sans-serif;
  --serif:"Source Serif 4",Georgia,serif;
  --bar:48px; --status:28px;
}
html,body,[data-testid="stApp"],[data-testid="stAppViewContainer"]{background:var(--bg)!important;font-family:var(--ui)}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
[data-testid="stMain"]{overflow:hidden}
[data-testid="stMainBlockContainer"]{padding:0 0 var(--status)!important;max-width:none!important}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:0}
[data-testid="stMarkdownContainer"] p{margin:0}
.stMarkdown{font-family:var(--ui)}
button,input,textarea{font-family:var(--ui)!important}

/* Top bar */
.st-key-topbar{height:var(--bar)!important;border-bottom:1px solid var(--line)!important;padding:0 12px 0 16px!important;justify-content:center!important}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center;gap:12px;flex-wrap:nowrap}
.st-key-topbar [data-testid="stColumn"]{min-width:0}
.logo{display:flex;align-items:center;gap:9px;font:600 15px var(--ui);letter-spacing:-.01em;color:var(--ink)}
.logo svg{width:22px;height:22px;flex:none}
.crumb{display:flex;align-items:center;justify-content:center;gap:8px;font-size:13.5px;color:var(--muted);white-space:nowrap;min-width:0}
.crumb .doc-ico{width:22px;height:22px;border-radius:5px;background:var(--red);color:#fff;display:grid;place-items:center;font:700 9px var(--ui);flex:none}
.crumb b{color:var(--ink);font-weight:600;overflow:hidden;text-overflow:ellipsis}
.st-key-topbar [data-testid="stPopover"]{display:flex;justify-content:flex-end}
.st-key-topbar [data-testid="stPopover"] button{height:32px;min-height:32px;padding:0 12px;border:1px solid var(--line-2);border-radius:7px;background:var(--sheet);color:var(--ink);font-size:13.5px;font-weight:500}
.st-key-topbar [data-testid="stPopover"] button:hover{border-color:var(--ink);color:var(--ink)}

/* Two panes */
.st-key-panes [data-testid="stHorizontalBlock"]{gap:0!important;align-items:stretch}
.st-key-docpane{height:calc(100vh - var(--bar) - var(--status))!important;overflow-y:auto!important;padding:32px 40px 96px!important;scroll-behavior:smooth!important}
.st-key-chatpane{height:calc(100vh - var(--bar) - var(--status))!important;background:var(--panel)!important;border-left:1px solid var(--line)!important;display:flex!important;flex-direction:column!important}
.st-key-chatpane>div{flex:none!important}
.st-key-thread{flex:1 1 0!important;min-height:0!important;overflow-y:auto!important;padding:20px 20px 24px!important;gap:22px!important;scroll-behavior:smooth!important}

/* Document sheets */
.sheet{max-width:720px;margin:0 auto 22px}
.sheet .running{display:flex;justify-content:space-between;gap:16px;font:400 11.5px var(--ui);color:var(--faint);padding:0 2px 6px}
.sheet .running span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pg{position:relative;background:#fff;border:1px solid var(--line);box-shadow:0 1px 2px rgba(22,22,20,.05),0 18px 40px -28px rgba(22,22,20,.28);line-height:0}
.pg img{display:block;width:100%;height:auto}
.hl{position:absolute;background:rgba(255,214,77,.42);mix-blend-mode:multiply;border-radius:2px;cursor:pointer;transition:background-color .2s}
.hl .tag{position:absolute;right:-9px;top:50%;transform:translateY(-50%);display:grid;place-items:center;min-width:17px;height:17px;padding:0 4px;border-radius:999px;background:var(--red);color:#fff;font:700 10px/1 var(--ui);mix-blend-mode:normal}
.hl.active,.hl:hover{background:rgba(255,196,0,.6)}
.gap{max-width:720px;margin:0 auto 22px;padding:14px;border:1px dashed var(--line-2);border-radius:8px;text-align:center;font:400 13px var(--ui);color:var(--faint)}
.st-key-morepages{align-items:center!important;margin-bottom:40px!important}
.st-key-morepages button{border:1px solid var(--line-2);border-radius:7px;background:var(--sheet);color:var(--ink);font-size:13.5px}
.st-key-morepages button:hover{border-color:var(--ink);color:var(--ink)}
.hl.flash{animation:flash 1.4s cubic-bezier(.22,1,.36,1)}
@keyframes flash{0%{box-shadow:0 0 0 6px rgba(200,54,28,.25)}100%{box-shadow:0 0 0 0 rgba(200,54,28,0)}}

/* Empty state */
.welcome{max-width:560px;margin:9vh auto 22px;text-align:left}
.welcome h1{font:600 38px/1.12 var(--serif);letter-spacing:-.02em;color:var(--ink);margin:0 0 12px;padding:0}
.welcome p{font-size:16px;line-height:1.6;color:var(--muted)}
.st-key-uploadcard{max-width:560px!important;margin:0 auto!important;gap:12px!important}
.howto{max-width:560px;margin:28px auto 0;display:grid;grid-template-columns:repeat(3,1fr);gap:20px;border-top:1px solid var(--line);padding-top:20px}
.howto b{display:block;font-size:13.5px;color:var(--ink);margin-bottom:4px}
.howto span{font-size:13px;line-height:1.5;color:var(--muted)}
[data-testid="stFileUploaderDropzone"]{background:var(--sheet)!important;border:1.5px dashed var(--line-2)!important;border-radius:12px!important}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--ink)!important}
[data-testid="stFileUploaderDropzone"] button{border:1px solid var(--ink)!important;background:var(--ink)!important;color:#fff!important;border-radius:7px!important}

/* Chat */
.chat-head{height:44px;display:flex;align-items:center;padding:0 20px;border-bottom:1px solid var(--line);font-size:13.5px;font-weight:600;color:var(--ink)}
.idle{font-size:14.5px;line-height:1.6;color:var(--muted)}
.tryq{font-size:12.5px;font-weight:600;color:var(--muted);margin-bottom:8px}
.st-key-suggest{gap:6px!important;margin-top:-14px!important}
.st-key-suggest button{min-height:30px;height:auto;padding:4px 10px;border:1px solid var(--line);border-radius:7px;background:var(--sheet);color:var(--muted);font-size:13px}
.st-key-suggest button:hover{border-color:var(--ink);color:var(--ink)}
.q{margin-left:auto;max-width:86%;width:fit-content;background:var(--ink);color:#F6F5F1;border-radius:12px 12px 3px 12px;padding:10px 14px;font-size:14.5px;line-height:1.45}
.a{font-size:15px;line-height:1.65;color:var(--text)}
.a p{margin:0 0 10px!important}
.c{display:inline-grid;place-items:center;min-width:18px;height:18px;padding:0 5px;border-radius:999px;background:var(--red-tint);color:var(--red-ink);font-size:10.5px;font-weight:700;vertical-align:2px;cursor:pointer;transition:background-color .15s,color .15s}
.c:hover,.c.active{background:var(--red);color:#fff}
.cards{display:grid;gap:8px;margin-top:6px}
.srccard{display:grid;grid-template-columns:auto 1fr auto;gap:3px 10px;align-items:start;border:1px solid var(--line);background:var(--sheet);border-radius:9px;padding:10px 12px;cursor:pointer;transition:border-color .15s,transform .15s}
.srccard:hover,.srccard.active{border-color:var(--ink)}
.srccard:hover{transform:translateY(-1px)}
.srccard .num{grid-row:1/3;min-width:20px;height:20px;border-radius:999px;background:var(--red);color:#fff;font-size:11px;font-weight:700;display:grid;place-items:center}
.srccard.old .num{background:var(--faint)}
.srccard .where{grid-column:2;font-size:12.5px;font-weight:600;color:var(--ink)}
.srccard .go{grid-column:3;grid-row:1/3;color:var(--faint);font-size:15px;line-height:20px}
.srccard .quote{grid-column:2;font:italic 400 13.5px/1.45 var(--serif);color:var(--muted);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.err{border:1px solid #EBC3B8;background:var(--red-tint);color:var(--red-ink);border-radius:9px;padding:10px 12px;font-size:14px;line-height:1.5}
.st-key-asks{padding:12px 16px 14px!important;border-top:1px solid var(--line)!important;gap:6px!important}
.st-key-asks .stButton button{min-height:28px;height:28px;padding:0 8px;border:0;background:none;color:var(--faint);font-size:12.5px}
.st-key-asks .stButton button:hover{background:var(--hover);color:var(--ink)}
[data-testid="stChatInput"]{border:1px solid var(--line-2)!important;border-radius:12px!important;background:var(--sheet)!important}
[data-testid="stChatInput"]:focus-within{border-color:var(--ink)!important;box-shadow:0 0 0 3px rgba(22,22,20,.06)!important}
[data-testid="stChatInput"] textarea{font-size:15px!important;color:var(--ink)!important}
[data-testid="stChatInputSubmitButton"]{background:var(--ink)!important;color:#fff!important;border-radius:8px!important}
[data-testid="stSpinner"]{font-size:13.5px;color:var(--muted)}

/* Status bar */
.status{position:fixed;left:0;right:0;bottom:0;height:var(--status);display:flex;align-items:center;justify-content:space-between;padding:0 16px;border-top:1px solid var(--line);background:var(--bg);font:400 12px var(--ui);color:var(--faint);z-index:50}
.status .ok{display:flex;align-items:center;gap:7px}
.status .ok i{width:6px;height:6px;border-radius:50%;background:#2E7D4F}
.status a{color:var(--muted)!important;text-decoration:none}
.status a:hover{color:var(--ink)!important;text-decoration:underline}

@media(max-width:900px){
  [data-testid="stMain"]{overflow:auto}
  .st-key-docpane,.st-key-chatpane{height:auto!important;overflow:visible!important;border-left:0!important}
  .st-key-docpane{padding:16px 12px 24px!important}
  .st-key-thread{flex:none!important;overflow:visible!important}
  .welcome{margin-top:24px}.welcome h1{font-size:30px}
  .howto{grid-template-columns:1fr;gap:12px}
  .crumb span.meta,.status .ok span{display:none}
}
/* Streamlit wraps each keyed container in a layout wrapper: let our sizes win */
.st-key-topbar,.st-key-docpane,.st-key-chatpane,.st-key-asks{flex:none!important}
[data-testid="stLayoutWrapper"]:has(>.st-key-thread){flex:1 1 0!important;min-height:0!important;display:flex!important;flex-direction:column!important}
.st-key-thread{flex:1 1 0!important;height:100%!important}
@media(max-width:900px){[data-testid="stLayoutWrapper"]:has(>.st-key-thread){flex:none!important}.st-key-thread{height:auto!important;flex:none!important;overflow:visible!important}.st-key-topbar [data-testid="stColumn"]:nth-child(2){display:none!important}.st-key-topbar [data-testid="stColumn"]:last-child{flex:1 1 auto!important}.st-key-topbar [data-testid="stPopover"] button p{display:none!important}.st-key-chatpane{min-height:60vh!important}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
chroma_client = chromadb.Client()


def normalise(raw):
    """Collapse whitespace. Returns the text and, for each of its characters, the index in the raw page text."""
    out, idx, space = [], [], False
    for i, ch in enumerate(raw):
        if ch.isspace():
            space = bool(out)
            continue
        if space:
            out.append(" ")
            idx.append(i - 1)
            space = False
        out.append(ch)
        idx.append(i)
    return "".join(out), idx


def extract_pages(data):
    """Return (page count, list of (page_number, text)) for pages that contain text."""
    doc = pdfium.PdfDocument(data)
    pages = []
    for i in range(len(doc)):
        text, _ = normalise(doc[i].get_textpage().get_text_range())
        if text:
            pages.append((i + 1, text))
    return len(doc), pages


def chunk_pages(pages, chunk_size=600, overlap=100):
    """Split each page into overlapping chunks and remember the page number."""
    chunks = []
    step = chunk_size - overlap
    for page_no, text in pages:
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            if end < len(text):
                cut = text.rfind(" ", start + step // 2, end)
                end = cut if cut != -1 else end  # end on a whole word
            piece = text[start:end].strip()
            if len(piece) > 40:
                chunks.append((page_no, piece))
            if end >= len(text):
                break
            nxt = text.find(" ", max(start + 1, end - overlap), end)
            start = nxt + 1 if nxt != -1 else end  # start on a whole word
    return chunks


def index_document(uploaded_file):
    """Build a fresh collection for this file and drop the previous one. Returns the page list."""
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else open(uploaded_file, "rb").read()
    try:
        total, pages = extract_pages(data)
    except Exception:
        return []
    if not pages:
        return []
    st.session_state.pdf_bytes = data
    st.session_state.page_total = total
    st.session_state.page_images = {}
    st.session_state.show_upto = 10

    old = st.session_state.get("collection_name")
    if old:
        try:
            chroma_client.delete_collection(old)
        except Exception:
            pass

    chunks = chunk_pages(pages)
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([c[1] for c in chunks]).toarray()

    name = f"doc_{uuid.uuid4().hex}"
    collection = chroma_client.create_collection(name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=[v.tolist() for v in vectors],
        documents=[c[1] for c in chunks],
        metadatas=[{"page": c[0]} for c in chunks],
    )
    st.session_state.collection_name = name
    st.session_state.vectorizer = vectorizer
    return pages


def retrieve(question, k=3):
    collection = chroma_client.get_collection(st.session_state.collection_name)
    q_vec = st.session_state.vectorizer.transform([question]).toarray()[0]
    res = collection.query(query_embeddings=[q_vec.tolist()], n_results=min(k, collection.count()))
    sources = [
        {"page": meta["page"], "text": doc}
        for doc, meta in zip(res["documents"][0], res["metadatas"][0])
    ]
    return sorted(sources, key=lambda s: s["page"])


# ---------------------------------------------------------------------------
# Generation (Groq)
# ---------------------------------------------------------------------------
GROQ_BASE = "https://api.groq.com/openai/v1"
# Preferred models, best first. The app uses the first one your account can access,
# so a retired model never breaks it. Set GROQ_MODEL to force a specific one.
PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]


def groq_headers():
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
    }


@st.cache_data(ttl=3600, show_spinner=False)
def pick_model():
    forced = os.getenv("GROQ_MODEL")
    if forced:
        return forced
    try:
        r = requests.get(f"{GROQ_BASE}/models", headers=groq_headers(), timeout=20)
        available = {m["id"] for m in r.json().get("data", [])}
    except Exception:
        return PREFERRED_MODELS[0]
    for model in PREFERRED_MODELS:
        if model in available:
            return model
    for model in sorted(available):
        if not any(x in model for x in ("whisper", "tts", "guard", "prompt")):
            return model
    return PREFERRED_MODELS[0]


def generate_answer(question, sources):
    """Return (ok, text). The text cites sources as [1], [2]…"""
    if not os.getenv("GROQ_API_KEY"):
        return False, "The GROQ_API_KEY is not set. Add it to your .env file or Streamlit secrets."
    context = "\n\n".join(f"[{i}] (page {s['page']}) {s['text']}" for i, s in enumerate(sources, start=1))
    prompt = f"""You are IntelliDocs, a careful document assistant.
Answer the question using only the numbered sources below. If the answer is not in the sources, say you couldn't find it in the document.
After each sentence that uses a source, add its number in square brackets, like [1] or [2].
Write in plain text (no markdown), in one to three short paragraphs.

Sources:
{context}

Question: {question}

Answer:"""
    payload = {
        "model": pick_model(),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
    }
    try:
        response = requests.post(f"{GROQ_BASE}/chat/completions", headers=groq_headers(), json=payload, timeout=60)
        data = response.json()
    except Exception:
        return False, "Couldn't reach the AI service. Please try again in a moment."
    if "choices" in data:
        return True, data["choices"][0]["message"]["content"].strip()
    return False, "The AI service returned an error: " + data.get("error", {}).get("message", "unknown error")


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def answer_html(text, sources, clickable):
    """Escape the answer, turn [n] into citation chips (or drop them for older answers), split paragraphs."""
    text = text.replace("**", "")
    out = []
    for para in [p.strip() for p in text.split("\n") if p.strip()]:
        safe = html.escape(para)

        def chip(m):
            n = int(m.group(1))
            if clickable and 1 <= n <= len(sources):
                return f'&nbsp;<span class="c" data-s="{n}" role="button" title="Page {sources[n - 1]["page"]}">{n}</span>'
            return ""

        safe = re.sub(r"\s*\[(\d+)\]", chip, safe)
        out.append(f"<p>{safe}</p>")
    return "".join(out)


def source_cards(sources, latest):
    cards = []
    for n, s in enumerate(sources, start=1):
        quote = s["text"] if len(s["text"]) <= 180 else s["text"][:180].rsplit(" ", 1)[0] + "…"
        attr = f'data-s="{n}"' if latest else f'data-page="{s["page"]}"'
        cards.append(
            f'<div class="srccard{"" if latest else " old"}" {attr} role="button">'
            f'<span class="num">{n}</span><span class="where">Page {s["page"]}</span><span class="go">›</span>'
            f'<span class="quote">“{html.escape(quote)}”</span></div>'
        )
    return f'<div class="cards">{"".join(cards)}</div>'


RENDER_SCALE = 1.6  # 612pt page -> ~980px image, sharp at the 680px display width


def page_image(page_no):
    """The page as a JPEG data URI, rendered once per session."""
    cache = st.session_state.page_images
    if page_no not in cache:
        page = pdfium.PdfDocument(st.session_state.pdf_bytes)[page_no - 1]
        img = page.render(scale=RENDER_SCALE).to_pil().convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=78, optimize=True)
        cache[page_no] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return cache[page_no]


def highlight_boxes(page_no, sources):
    """Rectangles (as % of the page) covering each source passage on this page."""
    page = pdfium.PdfDocument(st.session_state.pdf_bytes)[page_no - 1]
    width, height = page.get_size()
    textpage = page.get_textpage()
    text, idx = normalise(textpage.get_text_range())
    boxes = []
    for n, s in enumerate(sources, start=1):
        if s["page"] != page_no:
            continue
        pos = text.find(s["text"])
        if pos == -1:
            continue
        first, last = idx[pos], idx[pos + len(s["text"]) - 1]
        rects = []
        for k in range(textpage.count_rects(first, last - first + 1)):
            left, bottom, right, top = textpage.get_rect(k)
            if right - left < 1:
                continue
            rects.append((left / width * 100, (height - top) / height * 100, (right - left) / width * 100, (top - bottom) / height * 100))
        boxes.append((n, rects))
    return boxes


def page_html(page_no, sources, file_name):
    """One real PDF page with the latest answer's sources boxed in yellow."""
    marks = []
    for n, rects in highlight_boxes(page_no, sources):
        for j, (x, y, w, h) in enumerate(rects):
            ident = f' id="src-{n}"' if j == 0 else ""
            tag = f'<span class="tag">{n}</span>' if j == len(rects) - 1 else ""
            marks.append(
                f'<span class="hl"{ident} data-s="{n}" style="left:{x - .4:.2f}%;top:{y - .3:.2f}%;'
                f'width:{w + .8:.2f}%;height:{h + .6:.2f}%">{tag}</span>'
            )
    return (
        f'<article class="sheet" id="page-{page_no}"><div class="running"><span>{html.escape(file_name)}</span>'
        f'<span>{page_no}</span></div><div class="pg"><img src="{page_image(page_no)}" alt="Page {page_no}" loading="lazy">'
        f"{''.join(marks)}</div></article>"
    )


def page_gap(a, b):
    label = f"Page {a}" if a == b else f"Pages {a}–{b}"
    return f'<div class="gap">{label} not loaded yet</div>'


LOGO = (
    '<div class="logo"><svg viewBox="0 0 22 22" aria-hidden="true"><rect x="3.5" y="2" width="13" height="18" rx="2" '
    'fill="#fff" stroke="#161614" stroke-width="1.6"/><rect x="6.5" y="6.5" width="10" height="3.2" rx=".6" fill="#C8361C"/>'
    '<path d="M6.5 12.8h7M6.5 15.6h4.5" stroke="#161614" stroke-width="1.5" stroke-linecap="round"/></svg>IntelliDocs</div>'
)

# Two-way linking between citations and highlighted passages, and scroll-to-source after a new answer.
LINKER = """
<script>
const P = window.parent, D = P.document;
if (!P.__idocsLinked) {
  P.__idocsLinked = true;
  const pane = () => D.querySelector('.st-key-docpane');
  P.__idocsGo = (sel) => {
    const el = D.querySelector(sel), p = pane();
    if (!el || !p) return;
    if (p.scrollHeight > p.clientHeight + 4) {
      const top = el.getBoundingClientRect().top - p.getBoundingClientRect().top + p.scrollTop - 120;
      p.scrollTo({top, behavior: 'smooth'});
    } else el.scrollIntoView({behavior: 'smooth', block: 'center'});
    if (el.classList.contains('hl')) { el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash'); }
  };
  D.addEventListener('click', (e) => {
    const hl = e.target.closest('.hl');
    if (hl) { const c = D.querySelector('.srccard[data-s="' + hl.dataset.s + '"]'); if (c) c.scrollIntoView({behavior: 'smooth', block: 'center'}); return; }
    const s = e.target.closest('.c[data-s], .srccard[data-s]');
    if (s) { P.__idocsGo('#src-' + s.dataset.s); return; }
    const o = e.target.closest('.srccard[data-page]');
    if (o) P.__idocsGo('#page-' + o.dataset.page);
  });
  const act = (e, on) => {
    const t = e.target.closest && e.target.closest('.c[data-s], .hl[data-s], .srccard[data-s]');
    if (t) D.querySelectorAll('.c[data-s="' + t.dataset.s + '"], .hl[data-s="' + t.dataset.s + '"], .srccard[data-s="' + t.dataset.s + '"]').forEach(x => x.classList.toggle('active', on));
  };
  D.addEventListener('mouseover', (e) => act(e, true));
  D.addEventListener('mouseout', (e) => act(e, false));
}
const t = D.querySelector('.st-key-thread'); if (t) t.scrollTop = t.scrollHeight;
if (JUMP) setTimeout(() => P.__idocsGo('#src-1'), 350);
</script>
"""

# ---------------------------------------------------------------------------
# State: index a new upload before drawing anything
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("pages", [])
ss.setdefault("jump", False)
ss.setdefault("pending", None)

for key in ("pdf_next", "pdf_first"):
    f = ss.get(key)
    if f is not None and ss.get("file_id") != f.file_id:
        with st.spinner("Reading your document…"):
            pages = index_document(f)
        ss.file_id = f.file_id
        if pages:
            ss.pages = pages
            ss.file_name = f.name
            ss.history = []
            ss.no_text = None
        else:
            ss.no_text = f.name
        break

ready = bool(ss.pages)

# ---------------------------------------------------------------------------
# Top bar
# ---------------------------------------------------------------------------
with st.container(key="topbar"):
    left, mid, right = st.columns([1, 2, 1], vertical_alignment="center")
    left.markdown(LOGO, unsafe_allow_html=True)
    if ready:
        n = len(ss.pages)
        mid.markdown(
            f'<div class="crumb"><span class="doc-ico">PDF</span><b>{html.escape(ss.file_name)}</b>'
            f'<span class="meta">· {n} page{"s" if n != 1 else ""}</span></div>',
            unsafe_allow_html=True,
        )
        with right.popover("Open another PDF", icon=":material/upload:"):
            st.file_uploader("Choose a PDF", type="pdf", key="pdf_next")
            if ss.get("no_text"):
                st.caption(f"No text found in {ss.no_text}. Scanned PDFs aren't supported yet.")

# ---------------------------------------------------------------------------
# Panes
# ---------------------------------------------------------------------------
latest_sources = ss.history[-1]["sources"] if ss.history and ss.history[-1]["ok"] else []

with st.container(key="panes"):
    doc_col, chat_col = st.columns([1.6, 1])

    with doc_col:
        with st.container(key="docpane"):
            if ready:
                wanted = set(range(1, ss.show_upto + 1))
                for item in ss.history:
                    wanted |= {s["page"] for s in item.get("sources", [])}
                parts, gap_start = [], None
                for p in range(1, ss.page_total + 1):
                    if p in wanted:
                        if gap_start:
                            parts.append(page_gap(gap_start, p - 1))
                            gap_start = None
                        parts.append(page_html(p, latest_sources, ss.file_name))
                    elif gap_start is None:
                        gap_start = p
                if gap_start:
                    parts.append(page_gap(gap_start, ss.page_total))
                st.markdown("".join(parts), unsafe_allow_html=True)
                if ss.show_upto < ss.page_total:
                    with st.container(key="morepages"):
                        if st.button(f"Load {min(10, ss.page_total - ss.show_upto)} more pages", icon=":material/expand_more:"):
                            ss.show_upto += 10
                            st.rerun()
            else:
                st.markdown(
                    '<div class="welcome"><h1>Ask your PDF. See where every answer comes from.</h1>'
                    "<p>Upload a document and ask questions in plain language. Each answer points to the exact "
                    "passage it came from, highlighted on the page.</p></div>",
                    unsafe_allow_html=True,
                )
                with st.container(key="uploadcard"):
                    st.file_uploader("Upload a PDF", type="pdf", key="pdf_first", label_visibility="collapsed")
                    if ss.get("no_text"):
                        st.markdown(
                            f'<div class="err">No text found in {html.escape(ss.no_text)}. Scanned (image-only) PDFs '
                            "aren't supported yet. Try a PDF where you can select the text.</div>",
                            unsafe_allow_html=True,
                        )
                st.markdown(
                    '<div class="howto"><div><b>Upload</b><span>Any PDF with selectable text.</span></div>'
                    "<div><b>Ask</b><span>Questions in your own words.</span></div>"
                    "<div><b>Check</b><span>Click a number to see the passage on the page.</span></div></div>",
                    unsafe_allow_html=True,
                )

    with chat_col:
        with st.container(key="chatpane"):
            st.markdown('<div class="chat-head">Ask this document</div>', unsafe_allow_html=True)

            with st.container(key="thread"):
                if not ready:
                    st.markdown(
                        '<div class="idle">Answers appear here once a PDF is open. Only the few passages that match '
                        "your question are sent to the AI model, and your file isn't stored.</div>",
                        unsafe_allow_html=True,
                    )
                elif not ss.history and not ss.pending:
                    st.markdown('<div class="tryq">Try asking</div>', unsafe_allow_html=True)
                    with st.container(key="suggest"):
                        for s in ("What is this document about?", "Summarise the key points", "What are the main conclusions?"):
                            if st.button(s, key=f"sg_{s}"):
                                ss.pending = s
                                st.rerun()

                last = len(ss.history) - 1
                for i, item in enumerate(ss.history):
                    st.markdown(f'<div class="q">{html.escape(item["q"])}</div>', unsafe_allow_html=True)
                    if item["ok"]:
                        st.markdown(
                            f'<div class="a">{answer_html(item["a"], item["sources"], i == last)}'
                            f'{source_cards(item["sources"], i == last)}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f'<div class="err">{html.escape(item["a"])}</div>', unsafe_allow_html=True)

                question = ss.pending
                if question:
                    ss.pending = None
                    st.markdown(f'<div class="q">{html.escape(question)}</div>', unsafe_allow_html=True)
                    with st.spinner("Finding the answer in your document…"):
                        sources = retrieve(question)
                        ok, answer = generate_answer(question, sources)
                    ss.history.append({"q": question, "a": answer, "ok": ok, "sources": sources})
                    ss.jump = ok
                    st.rerun()

            with st.container(key="asks"):
                typed = st.chat_input("Ask anything about this PDF" if ready else "Open a PDF to start", disabled=not ready)
                if ss.history:
                    if st.button("Clear conversation", icon=":material/edit_square:"):
                        ss.history = []
                        st.rerun()
                if typed:
                    ss.pending = typed
                    st.rerun()

# ---------------------------------------------------------------------------
# Status bar and linking script
# ---------------------------------------------------------------------------
status_left = (
    f'<span class="ok"><i></i>Indexed {len(ss.pages)} page{"s" if len(ss.pages) != 1 else ""}'
    "<span>&nbsp;· answers come only from this document</span></span>"
    if ready
    else "<span>Works with any PDF that has selectable text</span>"
)
st.markdown(
    f'<div class="status">{status_left}<span>Made by Shruti Sinha · '
    f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a></span></div>',
    unsafe_allow_html=True,
)
st.html(LINKER.replace("JUMP", "true" if ss.jump else "false"), unsafe_allow_javascript=True)
ss.jump = False
