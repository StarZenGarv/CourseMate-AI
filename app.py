import streamlit as st
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import os
import shutil
import tempfile
from datetime import datetime

load_dotenv()

HISTORY_DIR = "chat_histories"
DB_DIR      = "db"
PDF_DIR     = "kb_pdfs"          # ← persisted copies of uploaded PDFs
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(DB_DIR,      exist_ok=True)
os.makedirs(PDF_DIR,     exist_ok=True)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CourseMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg:       #0c0f0a;
    --surface:  #141a11;
    --border:   #2a3526;
    --accent:   #8dff6a;
    --accent2:  #3ddc84;
    --muted:    #4a6040;
    --text:     #e8f5e3;
    --text-dim: #7a9470;
    --danger:   #ff6b6b;
    --warn:     #ffd166;
}

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: var(--bg);
    color: var(--text);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: var(--bg) !important;
    border-bottom: 1px solid var(--border) !important;
}

.block-container { padding: 2rem 2rem 6rem; max-width: 960px; margin: auto; }

[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { font-family: 'DM Mono', monospace !important; }

/* ── Title ── */
.title-block {
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 2rem; padding-bottom: 1.2rem;
    border-bottom: 1px solid var(--border);
}
.title-block .icon { font-size: 2.4rem; line-height: 1; }
.title-block h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800; font-size: 2rem;
    color: var(--accent); margin: 0; letter-spacing: -0.03em;
}
.title-block span {
    font-size: 0.75rem; color: var(--text-dim);
    letter-spacing: 0.15em; text-transform: uppercase;
}

/* ── Section headers ── */
.section-header {
    font-family: 'Syne', sans-serif;
    font-weight: 700; font-size: 0.82rem;
    color: var(--accent); margin-bottom: 0.7rem;
    letter-spacing: 0.06em; text-transform: uppercase;
    display: flex; align-items: center; gap: 8px;
}

/* ── Upload zone ── */
.upload-zone {
    border: 1.5px dashed var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.4rem 1rem;
    margin-bottom: 1.4rem;
    background: #111710;
}

/* ── KB file manager ── */
.kb-manager {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.4rem;
}
.kb-file-row {
    display: flex; align-items: center;
    padding: 0.55rem 0.8rem;
    border-radius: 8px;
    background: #111710;
    border: 1px solid var(--border);
    margin-bottom: 0.45rem;
    gap: 10px;
}
.kb-file-row:last-child { margin-bottom: 0; }
.kb-file-icon { font-size: 1rem; flex-shrink: 0; }
.kb-file-name {
    font-size: 0.8rem; color: var(--text);
    flex: 1; overflow: hidden;
    white-space: nowrap; text-overflow: ellipsis;
}
.kb-file-meta {
    font-size: 0.65rem; color: var(--text-dim);
    flex-shrink: 0; white-space: nowrap;
}
.kb-empty {
    font-size: 0.78rem; color: var(--text-dim);
    text-align: center; padding: 1.2rem 0;
}

/* ── Chat bubbles ── */
.msg-wrapper { display: flex; flex-direction: column; gap: 1.2rem; margin-bottom: 1.5rem; }

.msg-user {
    align-self: flex-end; max-width: 75%;
    background: var(--accent); color: #0c0f0a;
    padding: 0.75rem 1.1rem;
    border-radius: 18px 18px 4px 18px;
    font-size: 0.88rem; line-height: 1.6; font-weight: 500;
}

.msg-ai {
    align-self: flex-start; max-width: 80%;
    background: var(--surface); color: var(--text);
    padding: 0.85rem 1.2rem;
    border-radius: 4px 18px 18px 18px;
    border: 1px solid var(--border);
    font-size: 0.88rem; line-height: 1.7;
}

.msg-label {
    font-size: 0.65rem; text-transform: uppercase;
    letter-spacing: 0.12em; color: var(--text-dim); margin-bottom: 0.3rem;
}

/* ── Source chips ── */
.sources-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.8rem; }
.source-chip {
    font-size: 0.65rem; background: #1c2a18;
    border: 1px solid var(--border); color: var(--accent2);
    padding: 2px 10px; border-radius: 20px; letter-spacing: 0.06em;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important; color: #0c0f0a !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
    font-size: 0.82rem !important; border: none !important;
    border-radius: 10px !important; padding: 0.6rem 1.4rem !important;
    letter-spacing: 0.04em !important; transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Danger button override */
button[data-testid="danger-btn"] { background: var(--danger) !important; color: #fff !important; }

/* File uploader */
[data-testid="stFileUploader"] section {
    background: #161d13 !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* ── Sidebar stat ── */
.sidebar-stat {
    background: #1a2416; border: 1px solid var(--border);
    border-radius: 10px; padding: 0.7rem 1rem; margin-bottom: 0.6rem;
    font-size: 0.78rem; color: var(--text-dim);
}
.sidebar-stat strong { color: var(--accent); font-size: 1.1rem; display: block; }

.stSpinner > div { border-top-color: var(--accent) !important; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

.empty-state { text-align: center; padding: 3rem 2rem; color: var(--text-dim); }
.empty-state .big { font-size: 3rem; margin-bottom: 0.8rem; }
.empty-state p { font-size: 0.82rem; line-height: 1.8; }

/* Expander */
details { background: transparent !important; }
summary { color: var(--accent2) !important; font-size: 0.8rem !important; }
</style>
""", unsafe_allow_html=True)


# ─── KB file helpers ──────────────────────────────────────────────────────────
def list_kb_files():
    """Return list of (filename, size_bytes, modified_time) for saved PDFs."""
    files = []
    for f in sorted(os.listdir(PDF_DIR)):
        if f.lower().endswith(".pdf"):
            path = os.path.join(PDF_DIR, f)
            stat = os.stat(path)
            files.append((f, stat.st_size, stat.st_mtime))
    return files

def delete_kb_file(filename):
    """Remove a single PDF from the KB folder."""
    path = os.path.join(PDF_DIR, filename)
    if os.path.exists(path):
        os.remove(path)

def clear_entire_kb():
    """Wipe all PDFs and the Chroma db folder."""
    shutil.rmtree(PDF_DIR, ignore_errors=True)
    shutil.rmtree(DB_DIR,  ignore_errors=True)
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(DB_DIR,  exist_ok=True)

def rebuild_kb_from_pdf_dir(k, fetch_k):
    """Re-embed everything in PDF_DIR into a fresh Chroma store."""
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return None
    splitter  = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    all_texts = []
    for fname in pdf_files:
        loader = PyPDFLoader(os.path.join(PDF_DIR, fname))
        docs   = loader.load()
        texts  = splitter.split_documents(docs)
        for t in texts:
            t.metadata["source_file"] = fname
        all_texts.extend(texts)
    shutil.rmtree(DB_DIR, ignore_errors=True)
    os.makedirs(DB_DIR, exist_ok=True)
    embeddings = HuggingFaceEmbeddings()
    db = Chroma.from_documents(all_texts, embeddings, persist_directory=DB_DIR)
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )


# ─── History helpers ──────────────────────────────────────────────────────────
def list_sessions():
    return sorted(
        [f for f in os.listdir(HISTORY_DIR) if f.endswith(".json")],
        reverse=True,
    )

def load_session(filename):
    with open(os.path.join(HISTORY_DIR, filename), "r") as f:
        return json.load(f)

def save_session(session_id, messages, title=None):
    data = {
        "id": session_id,
        "title": title or "Untitled Chat",
        "updated_at": datetime.now().isoformat(),
        "messages": [
            {
                "role": m["role"],
                "content": m["content"],
                "source_pages": m.get("source_pages", []),
            }
            for m in messages
        ],
    }
    with open(os.path.join(HISTORY_DIR, f"{session_id}.json"), "w") as f:
        json.dump(data, f, indent=2)

def delete_session(filename):
    path = os.path.join(HISTORY_DIR, filename)
    if os.path.exists(path):
        os.remove(path)

def new_session_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def session_title_from_messages(messages):
    for m in messages:
        if m["role"] == "user":
            q = m["content"].strip()
            return q[:45] + "…" if len(q) > 45 else q
    return "New Chat"


# ─── Chain helpers ────────────────────────────────────────────────────────────
def build_chain(model_name):
    llm    = ChatMistralAI(model=model_name)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are CourseMate, a helpful AI study assistant. Answer clearly and concisely."),
        ("human", """Use the following context to answer the question.
Context:
{context}

Question: {question}

If the answer is not in the context, say you don't know."""),
    ])
    return prompt | llm

@st.cache_resource(show_spinner="Loading knowledge base…")
def load_existing_chain(model_name, k, fetch_k):
    embeddings = HuggingFaceEmbeddings()
    retriever  = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
    ).as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )
    return retriever, build_chain(model_name)

def build_vectorstore_from_uploads(uploaded_files, k, fetch_k):
    splitter  = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    all_texts = []
    progress  = st.progress(0, text="Reading PDFs…")

    for i, uf in enumerate(uploaded_files):
        # Save a persistent copy to PDF_DIR
        dest = os.path.join(PDF_DIR, uf.name)
        with open(dest, "wb") as out:
            out.write(uf.getbuffer())

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uf.getbuffer())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs   = loader.load()
            texts  = splitter.split_documents(docs)
            for t in texts:
                t.metadata["source_file"] = uf.name
            all_texts.extend(texts)
        finally:
            os.unlink(tmp_path)
        progress.progress((i + 1) / len(uploaded_files), text=f"Processed {uf.name}")

    progress.progress(1.0, text="Building vector store…")
    embeddings = HuggingFaceEmbeddings()
    db = Chroma.from_documents(all_texts, embeddings, persist_directory=DB_DIR)
    progress.empty()
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )


# ─── Session State ────────────────────────────────────────────────────────────
for key, default in {
    "messages":          [],
    "chain":             None,
    "retriever":         None,
    "session_id":        new_session_id(),
    "session_title":     "New Chat",
    "pending_question":  None,
    "confirm_clear_kb":  False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:

    # Settings
    st.markdown("""<div style='font-family:Syne,sans-serif;font-weight:800;font-size:1.1rem;
        color:#8dff6a;letter-spacing:-0.02em;margin-bottom:1rem;'>⚙ Settings</div>""",
        unsafe_allow_html=True)

    model_choice = st.selectbox(
        "Model",
        ["mistral-large-latest", "mistral-small-latest", "open-mistral-7b"],
        index=0,
    )
    k       = st.slider("Results to use (k)", 1, 6, 2)
    fetch_k = st.slider("Candidates to fetch", 5, 20, 10)

    if st.button("🚀 Load Existing KB"):
        with st.spinner("Loading…"):
            try:
                load_existing_chain.clear()
                st.session_state.retriever, st.session_state.chain = \
                    load_existing_chain(model_choice, k, fetch_k)
                st.success("Knowledge base loaded!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")

    # Chat History
    st.markdown("""<div style='font-family:Syne,sans-serif;font-weight:800;font-size:1.1rem;
        color:#8dff6a;letter-spacing:-0.02em;margin-bottom:0.8rem;'>🗂 Chat History</div>""",
        unsafe_allow_html=True)

    if st.button("＋ New Chat"):
        if st.session_state.messages:
            save_session(
                st.session_state.session_id,
                st.session_state.messages,
                session_title_from_messages(st.session_state.messages),
            )
        st.session_state.messages          = []
        st.session_state.session_id        = new_session_id()
        st.session_state.session_title     = "New Chat"
        st.session_state.pending_question  = None
        st.rerun()

    sessions = list_sessions()
    if not sessions:
        st.markdown("<div style='font-size:0.75rem;color:#4a6040;'>No saved chats yet.</div>",
                    unsafe_allow_html=True)
    else:
        for fname in sessions:
            sid = fname.replace(".json", "")
            try:
                data = load_session(fname)
            except Exception:
                continue
            is_active = sid == st.session_state.session_id
            updated   = data.get("updated_at", "")[:16].replace("T", " ")
            msg_count = len([m for m in data.get("messages", []) if m["role"] == "user"])
            label     = f"{'▶ ' if is_active else ''}{data.get('title', sid)}"

            col_a, col_b = st.columns([5, 1])
            with col_a:
                if st.button(label, key=f"load_{sid}",
                             help=f"{msg_count} question(s) · {updated}",
                             use_container_width=True):
                    if not is_active:
                        if st.session_state.messages:
                            save_session(
                                st.session_state.session_id,
                                st.session_state.messages,
                                session_title_from_messages(st.session_state.messages),
                            )
                        raw = load_session(fname)
                        st.session_state.messages = [
                            {"role": m["role"], "content": m["content"],
                             "sources": [], "source_pages": m.get("source_pages", [])}
                            for m in raw.get("messages", [])
                        ]
                        st.session_state.session_id    = sid
                        st.session_state.session_title = raw.get("title", sid)
                        st.session_state.pending_question = None
                        st.rerun()
            with col_b:
                if st.button("🗑", key=f"del_{sid}", help="Delete"):
                    delete_session(fname)
                    if is_active:
                        st.session_state.messages         = []
                        st.session_state.session_id       = new_session_id()
                        st.session_state.session_title    = "New Chat"
                        st.session_state.pending_question = None
                    st.rerun()

    st.markdown("---")
    user_msgs = len([m for m in st.session_state.messages if m["role"] == "user"])
    st.markdown(f"""
    <div class='sidebar-stat'><strong>{user_msgs}</strong>Questions this session</div>
    <div class='sidebar-stat'><strong>{len(sessions)}</strong>Saved sessions</div>
    """, unsafe_allow_html=True)


# ─── Auto-load KB ─────────────────────────────────────────────────────────────
if st.session_state.chain is None:
    try:
        st.session_state.retriever, st.session_state.chain = \
            load_existing_chain(model_choice, k, fetch_k)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='title-block'>
    <div class='icon'>🎓</div>
    <div>
        <h1>CourseMate AI</h1>
        <span>PDF · RAG · Mistral</span>
    </div>
</div>""", unsafe_allow_html=True)

# ── Tabs: Upload  |  Knowledge Base  |  Chat ─────────────────────────────────
tab_upload, tab_kb, tab_chat = st.tabs(["📤 Upload PDFs", "🗄 Knowledge Base", "💬 Chat"])


# ════════════════════════════════════════════════════
# TAB 1 — Upload PDFs
# ════════════════════════════════════════════════════
with tab_upload:
    st.markdown("<div class='section-header'>📤 Upload PDFs to Knowledge Base</div>",
                unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        st.markdown(f"""<div style='font-size:0.78rem;color:var(--text-dim);margin:0.6rem 0;'>
        {len(uploaded_files)} file(s) selected</div>""", unsafe_allow_html=True)

        if st.button("⚡ Process & Add to Knowledge Base"):
            try:
                retriever = build_vectorstore_from_uploads(uploaded_files, k, fetch_k)
                st.session_state.retriever = retriever
                st.session_state.chain     = build_chain(model_choice)
                load_existing_chain.clear()
                st.success(f"✅ {len(uploaded_files)} PDF(s) added! Switch to **Knowledge Base** tab to manage them.")
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.markdown("""<div style='font-size:0.8rem;color:#4a6040;margin-top:0.5rem;line-height:1.9;'>
        Drag & drop one or more PDFs above, then click <b>Process & Add to Knowledge Base</b>.<br>
        Uploaded files are saved and can be managed from the <b>Knowledge Base</b> tab.<br>
        If you've processed PDFs before, use <b>Load Existing KB</b> in the sidebar.
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════
# TAB 2 — Knowledge Base Manager
# ════════════════════════════════════════════════════
with tab_kb:
    st.markdown("<div class='section-header'>🗄 Manage Knowledge Base Files</div>",
                unsafe_allow_html=True)

    kb_files = list_kb_files()

    if not kb_files:
        st.markdown("""<div class='kb-empty'>
            📭 No PDF files in the knowledge base yet.<br>
            <span style='font-size:0.7rem;'>Go to the <b>Upload PDFs</b> tab to add some.</span>
        </div>""", unsafe_allow_html=True)
    else:
        # Stats row
        total_size = sum(s for _, s, _ in kb_files)
        st.markdown(f"""<div style='font-size:0.72rem;color:var(--text-dim);margin-bottom:1rem;'>
        {len(kb_files)} file(s) · {total_size // 1024:,} KB total
        </div>""", unsafe_allow_html=True)

        # File list with individual delete
        for fname, fsize, fmtime in kb_files:
            modified = datetime.fromtimestamp(fmtime).strftime("%Y-%m-%d %H:%M")
            size_str = f"{fsize // 1024} KB" if fsize >= 1024 else f"{fsize} B"

            col_name, col_meta, col_del = st.columns([5, 2, 1])
            with col_name:
                st.markdown(f"""<div class='kb-file-row'>
                    <span class='kb-file-icon'>📄</span>
                    <span class='kb-file-name'>{fname}</span>
                </div>""", unsafe_allow_html=True)
            with col_meta:
                st.markdown(f"""<div style='font-size:0.68rem;color:var(--text-dim);
                    padding-top:0.55rem;'>{size_str} · {modified}</div>""",
                    unsafe_allow_html=True)
            with col_del:
                if st.button("🗑", key=f"kbdel_{fname}", help=f"Remove {fname}"):
                    delete_kb_file(fname)
                    # Rebuild KB without the deleted file
                    remaining = [f for f, _, _ in list_kb_files()]
                    if remaining:
                        with st.spinner(f"Rebuilding KB without {fname}…"):
                            retriever = rebuild_kb_from_pdf_dir(k, fetch_k)
                            st.session_state.retriever = retriever
                            st.session_state.chain     = build_chain(model_choice)
                            load_existing_chain.clear()
                        st.success(f"Removed {fname} and rebuilt knowledge base.")
                    else:
                        # No files left — reset everything
                        shutil.rmtree(DB_DIR, ignore_errors=True)
                        os.makedirs(DB_DIR, exist_ok=True)
                        load_existing_chain.clear()
                        st.session_state.retriever = None
                        st.session_state.chain     = None
                        st.warning("Knowledge base is now empty. Upload new PDFs to continue.")
                    st.rerun()

        st.markdown("---")

        # Clear all button with confirmation
        if not st.session_state.confirm_clear_kb:
            if st.button("🗑 Clear Entire Knowledge Base", key="clear_kb_btn"):
                st.session_state.confirm_clear_kb = True
                st.rerun()
        else:
            st.warning("⚠ This will delete **all** PDFs and the vector store. Are you sure?")
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("✅ Yes, delete everything", key="confirm_yes"):
                    clear_entire_kb()
                    load_existing_chain.clear()
                    st.session_state.retriever        = None
                    st.session_state.chain            = None
                    st.session_state.confirm_clear_kb = False
                    st.success("Knowledge base cleared.")
                    st.rerun()
            with col_no:
                if st.button("❌ Cancel", key="confirm_no"):
                    st.session_state.confirm_clear_kb = False
                    st.rerun()

        st.markdown("""<div style='font-size:0.7rem;color:#3a5035;margin-top:0.8rem;line-height:1.8;'>
        💡 Deleting a file removes it from disk and rebuilds the vector store automatically.
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════
# TAB 3 — Chat
# ════════════════════════════════════════════════════
with tab_chat:

    if st.session_state.session_title != "New Chat":
        st.markdown(f"""<div style='font-size:0.72rem;color:#4a6040;margin-bottom:1rem;'>
        📂 {st.session_state.session_title}</div>""", unsafe_allow_html=True)

    # KB status banner
    kb_files_now = list_kb_files()
    if kb_files_now and st.session_state.chain:
        names = ", ".join(f[0] for f in kb_files_now[:3])
        extra = f" +{len(kb_files_now)-3} more" if len(kb_files_now) > 3 else ""
        st.markdown(f"""<div style='font-size:0.72rem;color:#4a6040;
            background:#111710;border:1px solid #2a3526;border-radius:8px;
            padding:6px 12px;margin-bottom:1rem;'>
            📚 Active KB: {names}{extra}
        </div>""", unsafe_allow_html=True)
    elif not st.session_state.chain:
        st.info("No knowledge base loaded. Go to **Upload PDFs** tab to add PDFs first.", icon="ℹ️")

    # Messages
    if not st.session_state.messages:
        st.markdown("""
        <div class='empty-state'>
            <div class='big'>💬</div>
            <p>Upload PDFs and ask anything about them.<br>
            Chats are saved automatically in the sidebar.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("<div class='msg-wrapper'>", unsafe_allow_html=True)
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div>
                    <div class='msg-label'>You</div>
                    <div class='msg-user'>{msg['content']}</div>
                </div>""", unsafe_allow_html=True)
            else:
                source_pages = msg.get("source_pages", []) or [
                    s.metadata.get("page", "?") for s in msg.get("sources", [])
                ]
                sources_html = ""
                if source_pages:
                    chips = "".join(
                        f"<span class='source-chip'>📄 p.{p+1 if isinstance(p, int) else p}</span>"
                        for p in source_pages
                    )
                    sources_html = f"<div class='sources-row'>{chips}</div>"
                st.markdown(f"""
                <div>
                    <div class='msg-label'>CourseMate</div>
                    <div class='msg-ai'>{msg['content']}{sources_html}</div>
                </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Input
    question = st.chat_input("Ask anything about your PDF…")

    if question:
        st.session_state.pending_question = question

    if st.session_state.pending_question:
        q = st.session_state.pending_question
        st.session_state.pending_question = None

        if st.session_state.chain is None:
            st.error("No knowledge base loaded. Upload a PDF first.")
        else:
            st.session_state.messages.append({"role": "user", "content": q})
            with st.spinner("Thinking…"):
                try:
                    docs    = st.session_state.retriever.invoke(q)
                    context = "\n\n".join([doc.page_content for doc in docs])
                    resp    = st.session_state.chain.invoke({
                        "context": context,
                        "question": q,
                    })
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp.content,
                        "sources": docs,
                        "source_pages": [d.metadata.get("page", "?") for d in docs],
                    })
                except Exception as e:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"⚠ Error: {e}",
                        "sources": [],
                        "source_pages": [],
                    })

            st.session_state.session_title = session_title_from_messages(st.session_state.messages)
            save_session(
                st.session_state.session_id,
                st.session_state.messages,
                st.session_state.session_title,
            )
            st.rerun()