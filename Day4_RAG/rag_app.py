import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load variables from .env if present
load_dotenv()

st.set_page_config(page_title="Ask Across PDFs: 🗣️", page_icon="📚", layout="wide")
st.title("Ask Across PDFs: 🗣️")

# Fail fast if OPENAI_API_KEY is missing
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY not found in environment. "
        "Add it to your .env file or set it in PowerShell before running the app."
    )
    st.stop()

# Defaults (single source of truth for reset)
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_MODEL = "gpt-4o-mini"
MODEL_OPTIONS = ["gpt-4o-mini", "gpt-4o"]

# Session state initialization
if "store" not in st.session_state:
    st.session_state.store = None
if "indexed_signature" not in st.session_state:
    st.session_state.indexed_signature = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "reset_version" not in st.session_state:
    st.session_state.reset_version = 0


def reset_app() -> None:
    """Clear FAISS index, signatures, and bump widget keys to restore defaults."""
    st.session_state.store = None
    st.session_state.indexed_signature = None
    st.session_state.chunk_count = 0
    st.session_state.reset_version += 1


v = st.session_state.reset_version

# Sidebar tuning controls
with st.sidebar:
    st.header("Retrieval & Chunking")
    chunk_size = st.slider(
        "Chunk size (chars)",
        min_value=300,
        max_value=2500,
        value=DEFAULT_CHUNK_SIZE,
        step=100,
        key=f"chunk_size_{v}",
    )
    max_overlap = max(0, min(500, chunk_size // 2))
    chunk_overlap = st.slider(
        "Chunk overlap (chars)",
        min_value=0,
        max_value=max_overlap,
        value=min(DEFAULT_CHUNK_OVERLAP, max_overlap),
        step=25,
        key=f"chunk_overlap_{v}",
    )
    top_k = st.slider(
        "Top-K chunks to retrieve",
        min_value=1,
        max_value=12,
        value=DEFAULT_TOP_K,
        step=1,
        key=f"top_k_{v}",
    )
    model_name = st.selectbox(
        "Chat model",
        options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(DEFAULT_MODEL),
        key=f"model_name_{v}",
    )

    st.divider()
    if st.button("Clear & Reset All", use_container_width=True, key=f"reset_btn_{v}"):
        reset_app()
        st.rerun()


def build_faiss_store(
    files,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    """Load PDFs via temp files, normalize metadata, chunk, and build one FAISS store."""
    all_pages = []
    empty_files = []

    for uploaded_file in files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            pages = loader.load()

            if not pages:
                empty_files.append(uploaded_file.name)
                continue

            for doc in pages:
                raw_page = doc.metadata.get("page")
                clean_page = (raw_page + 1) if isinstance(raw_page, int) else 1
                doc.metadata["source"] = uploaded_file.name
                doc.metadata["page"] = clean_page

            all_pages.extend(pages)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(all_pages)
    chunks = [c for c in chunks if c.page_content.strip()]

    if not chunks:
        return None, [], empty_files

    embeddings = OpenAIEmbeddings()
    store = FAISS.from_documents(chunks, embeddings)
    return store, chunks, empty_files


def format_citations(docs) -> str:
    """Deduplicate citations while preserving retrieval order."""
    seen = set()
    citations = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown.pdf")
        page = doc.metadata.get("page", 1)
        label = f"{source} - page {page}"
        if label not in seen:
            seen.add(label)
            citations.append(label)
    return " | ".join(citations)


def answer_question(
    store: FAISS,
    question: str,
    k: int = DEFAULT_TOP_K,
    model: str = DEFAULT_MODEL,
):
    """Retrieve chunks, detect/surface contradictions, and generate a grounded answer."""
    available_vectors = store.index.ntotal if hasattr(store, "index") else k
    effective_k = max(1, min(k, available_vectors))
    docs = store.similarity_search(question, k=effective_k)

    context_blocks = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown.pdf")
        page = doc.metadata.get("page", 1)
        context_blocks.append(
            f"[Chunk {idx} | {source} - page {page}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_blocks)
    llm = ChatOpenAI(model=model, temperature=0)

    system_prompt = (
        "You are a careful multi-document assistant. Answer strictly using the "
        "provided PDF excerpts. If the excerpts do not contain the answer, say so. "
        "CRITICAL: If two or more excerpts disagree, contradict, or state different "
        "rules/numbers/dates, do NOT silently pick one. Explicitly surface each "
        "conflicting claim and cite its source and page number."
    )
    user_prompt = f"Question:\n{question}\n\nExcerpts:\n{context}"

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return response.content, docs, effective_k


# Multi-PDF uploader + inline clear action
upload_col, clear_col = st.columns([5, 1])
with upload_col:
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type="pdf",
        accept_multiple_files=True,
        key=f"pdf_uploader_{v}",
    )
with clear_col:
    st.write("")  # vertical alignment with uploader
    if st.button("Clear", use_container_width=True, key=f"inline_clear_{v}"):
        reset_app()
        st.rerun()

if uploaded_files:
    st.info(
        f"{len(uploaded_files)} PDF(s) selected: "
        + ", ".join(f.name for f in uploaded_files)
    )

    current_signature = (
        tuple((f.name, f.size) for f in uploaded_files),
        chunk_size,
        chunk_overlap,
    )
    needs_reindex = current_signature != st.session_state.indexed_signature

    if st.button("Index PDFs", type="primary", key=f"index_btn_{v}") or (
        st.session_state.store is None and needs_reindex
    ):
        with st.spinner("Loading, chunking, and indexing PDFs..."):
            store, chunks, empty_files = build_faiss_store(
                uploaded_files,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if empty_files:
                st.warning(
                    "Skipped PDFs with no extractable text: " + ", ".join(empty_files)
                )
            if store is None:
                st.session_state.store = None
                st.session_state.chunk_count = 0
                st.error(
                    "No extractable text found in the uploaded PDFs "
                    "(scanned/image-only PDFs need OCR first)."
                )
            else:
                st.session_state.store = store
                st.session_state.chunk_count = len(chunks)
                st.session_state.indexed_signature = current_signature
                st.success(f"Indexed {len(chunks)} chunks")
    elif needs_reindex:
        st.warning(
            "Files or chunk settings changed. Click **Index PDFs** to rebuild the FAISS index."
        )
else:
    st.session_state.store = None
    st.session_state.indexed_signature = None
    st.session_state.chunk_count = 0
    st.caption("Upload PDF files above to get started.")

# Q&A section
if st.session_state.store is not None:
    st.divider()
    st.caption(
        f"Active index: {st.session_state.chunk_count} chunks | "
        f"chunk_size={chunk_size}, overlap={chunk_overlap}"
    )
    question = st.text_input(
        "Ask a question across your uploaded PDFs",
        key=f"question_input_{v}",
    )

    if question.strip():
        with st.spinner("Retrieving relevant passages and synthesizing answer..."):
            answer, docs, effective_k = answer_question(
                st.session_state.store,
                question.strip(),
                k=top_k,
                model=model_name,
            )

        st.markdown("### Answer")
        st.write(answer)

        citations = format_citations(docs)
        if citations:
            st.markdown(f"**Sources:** {citations}")

        if effective_k < top_k:
            st.caption(
                f"Retrieved {effective_k} chunks (capped to total indexed vectors)."
            )

        with st.expander("Supporting chunks"):
            for i, doc in enumerate(docs, start=1):
                source = doc.metadata.get("source", "unknown.pdf")
                page = doc.metadata.get("page", 1)
                st.markdown(f"**{i}. {source} — page {page}**")
                st.caption(doc.page_content)
