"""Streamlit interface for the RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

# Ensure local 'src' imports resolve cleanly regardless of launch directory on Windows/Linux
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import ChatAnswer, DatasetChatbot  # noqa: E402
from src.data_loader import DatasetError  # noqa: E402
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, EmbeddingModel  # noqa: E402
from src.llm import GroqAnswerGenerator  # noqa: E402
from src.retriever import FALLBACK_RESPONSE  # noqa: E402

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "college_faq.csv"
SAMPLE_QUESTIONS = [
    "What B.Tech courses are offered?",
    "What is the eligibility criteria for B.Tech admission?",
    "What is the annual tuition fee for B.Tech?",
    "What were the placement statistics and top recruiters?",
    "What hostel facilities and fees are available?",
]


@st.cache_resource(show_spinner="Loading sentence-transformer embedding model (all-MiniLM-L6-v2)...")
def get_cached_embedding_model(model_name: str) -> EmbeddingModel:
    """Load and cache the CPU SentenceTransformer model once across sessions."""
    return EmbeddingModel(model_name=model_name, device="cpu")


def _compute_dataset_signature(raw_bytes: bytes, source_name: str) -> str:
    """Compute a stable hash to avoid re-embedding the same dataset across questions."""
    digest = hashlib.sha256()
    digest.update(source_name.encode("utf-8", errors="ignore"))
    digest.update(b"::")
    digest.update(raw_bytes)
    return digest.hexdigest()


def _render_retrieved_records(message: dict[str, Any]) -> None:
    """Render expandable retrieved source records and similarity scores."""
    candidates = message.get("candidates") or []
    matched_ids = set(message.get("matched_ids") or [])
    threshold = message.get("threshold")

    if not candidates:
        return

    matched_count = len(matched_ids)
    expander_label = (
        f"Retrieved Source Records ({matched_count} matched / {len(candidates)} inspected"
        + (f", threshold {threshold:.2f})" if threshold is not None else ")")
    )

    with st.expander(expander_label, expanded=False):
        for item in candidates:
            is_matched = item["doc_index"] in matched_ids
            badge = "Above threshold" if is_matched else "Below threshold"
            st.markdown(
                f"**Rank {item['rank']} — {item['row_id']}** "
                f"(Original Row `{item['original_row_number']}` | "
                f"Similarity: `{item['score']:.4f}` | Status: `{badge}`)"
            )
            st.caption(f"Source: {item['source']}")
            st.text(item["text"])
            st.divider()


def _serialize_answer_for_history(result: ChatAnswer) -> dict[str, Any]:
    """Convert a ChatAnswer into a session-state-safe message dictionary."""
    candidates_data: list[dict[str, Any]] = []
    matched_ids: list[int] = []
    threshold = None
    best_score = None

    if result.retrieval is not None:
        threshold = result.retrieval.threshold
        best_score = result.retrieval.best_score
        matched_ids = [r.record.doc_index for r in result.retrieval.matched_records]
        for r in result.retrieval.all_candidates:
            candidates_data.append(
                {
                    "rank": r.rank,
                    "doc_index": r.record.doc_index,
                    "row_id": r.record.row_id,
                    "original_row_number": r.record.original_row_number,
                    "source": r.record.source,
                    "score": r.score,
                    "text": r.record.searchable_text,
                }
            )

    return {
        "role": "assistant",
        "content": result.answer,
        "used_llm": result.used_llm,
        "fallback_triggered": result.fallback_triggered,
        "retrieval_only_mode": result.retrieval_only_mode,
        "error_message": result.error_message,
        "threshold": threshold,
        "best_score": best_score,
        "matched_ids": matched_ids,
        "candidates": candidates_data,
    }


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "dataset_signature" not in st.session_state:
        st.session_state.dataset_signature = None
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def main() -> None:
    """Run the Streamlit RAG-Based Dataset Chatbot application."""
    st.set_page_config(
        page_title="RAG-Based Dataset Chatbot",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()

    embedding_model_name = (
        os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    ).strip() or DEFAULT_EMBEDDING_MODEL
    default_top_k = int(os.getenv("DEFAULT_TOP_K") or 3)
    default_threshold = float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD") or 0.35)

    llm_generator = GroqAnswerGenerator(load_env=True)
    llm_status = llm_generator.get_status()

    # Sidebar Controls & Metadata
    with st.sidebar:
        st.header("Dataset & Retrieval Settings")

        dataset_mode = st.radio(
            "Dataset Source",
            options=["Demo College FAQ (college_faq.csv)", "Upload CSV or JSON"],
            index=0,
        )

        uploaded_file = None
        if dataset_mode == "Upload CSV or JSON":
            uploaded_file = st.file_uploader(
                "Upload a .csv or .json file",
                type=["csv", "json"],
                help="Uploaded datasets are processed locally in memory and indexed once.",
            )

        st.divider()
        st.subheader("Retrieval Parameters")
        top_k = st.slider(
            "Top-K Retrieved Records",
            min_value=1,
            max_value=10,
            value=max(1, min(10, default_top_k)),
            step=1,
            help="Maximum number of semantically similar dataset records to inspect.",
        )
        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.00,
            max_value=0.95,
            value=max(0.0, min(0.95, default_threshold)),
            step=0.05,
            help=(
                "Minimum cosine similarity required to accept retrieved context. "
                "Queries scoring below this threshold return the exact fallback message "
                "without calling the LLM."
            ),
        )

        st.divider()
        st.subheader("Groq API Status")
        if llm_status.configured:
            st.success(f"Configured | Model: `{llm_status.model}`")
        else:
            st.warning(
                "Not Configured — Retrieval-Only Testing Mode\n\n"
                "Set `GROQ_API_KEY` in `.env` to enable Groq LLM answer generation."
            )

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Load embedding model once
    try:
        embedding_model = get_cached_embedding_model(embedding_model_name)
    except EmbeddingError as exc:
        st.title("RAG-Based Dataset Chatbot")
        st.error(f"Embedding Model Error: {exc}")
        st.stop()

    # Resolve active dataset bytes and filename
    dataset_bytes: bytes | None = None
    dataset_name: str = ""
    is_demo_dataset = dataset_mode == "Demo College FAQ (college_faq.csv)"

    if is_demo_dataset:
        if not DEFAULT_DATASET_PATH.exists():
            st.error(
                f"Default dataset not found at '{DEFAULT_DATASET_PATH}'. "
                "Please upload a CSV or JSON file from the sidebar."
            )
            st.stop()
        dataset_bytes = DEFAULT_DATASET_PATH.read_bytes()
        dataset_name = DEFAULT_DATASET_PATH.name
    elif uploaded_file is not None:
        dataset_bytes = uploaded_file.getvalue()
        dataset_name = uploaded_file.name
    else:
        st.title("RAG-Based Dataset Chatbot")
        st.caption(
            "Answers are generated strictly from the supplied CSV or JSON dataset using "
            "Sentence Transformers, FAISS similarity search, and Groq."
        )
        st.info("Upload a CSV or JSON dataset in the sidebar to begin, or switch to the Demo College FAQ.")
        st.stop()

    # Build/reuse FAISS index only when the dataset changes
    dataset_sig = _compute_dataset_signature(dataset_bytes, dataset_name)
    if st.session_state.dataset_signature != dataset_sig or st.session_state.chatbot is None:
        try:
            with st.spinner(f"Processing and indexing '{dataset_name}'..."):
                bot = DatasetChatbot(
                    embedding_model=embedding_model,
                    llm_generator=llm_generator,
                    default_top_k=top_k,
                    default_threshold=similarity_threshold,
                )
                bot.load_and_index(io.BytesIO(dataset_bytes), filename=dataset_name)
                st.session_state.chatbot = bot
                st.session_state.dataset_signature = dataset_sig
                st.session_state.messages = []
        except (DatasetError, EmbeddingError, Exception) as exc:
            st.title("RAG-Based Dataset Chatbot")
            st.error(f"Dataset Indexing Error: {exc}")
            st.stop()

    chatbot: DatasetChatbot = st.session_state.chatbot
    # Keep latest LLM status attached without re-indexing
    chatbot.llm = llm_generator

    # Sidebar Dataset Information (shown after successful indexing)
    with st.sidebar:
        st.divider()
        st.subheader("Dataset Information")
        if chatbot.summary and chatbot.loaded_dataset:
            st.markdown(f"**File:** `{chatbot.loaded_dataset.source_name}`")
            col_a, col_b = st.columns(2)
            col_a.metric("Indexed Rows", chatbot.summary.processed_rows)
            col_b.metric("Raw Rows", chatbot.summary.raw_rows)
            if chatbot.summary.duplicates_removed > 0:
                st.caption(f"Duplicates removed: {chatbot.summary.duplicates_removed}")
            if chatbot.summary.empty_rows_removed > 0:
                st.caption(f"Empty rows removed: {chatbot.summary.empty_rows_removed}")
            st.caption(f"Embedding model: `{embedding_model_name}` (CPU)")
            if is_demo_dataset:
                st.info(
                    "Demonstration Data Notice: `college_faq.csv` contains fictional "
                    "sample data for Horizon Institute of Technology and is not verified "
                    "information about an actual college."
                )

    # Main Chat Area
    st.title("RAG-Based Dataset Chatbot")
    st.caption(
        "Answers are strictly grounded in the supplied dataset. If the dataset does not contain "
        f"an answer, the chatbot returns: \"{FALLBACK_RESPONSE}\""
    )

    if is_demo_dataset:
        with st.expander("Sample Questions for Demo College FAQ", expanded=False):
            cols = st.columns(len(SAMPLE_QUESTIONS))
            for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
                if cols[idx].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = sample_q

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                if message.get("error_message") and not message.get("fallback_triggered"):
                    st.warning(message["error_message"])
                st.markdown(message["content"])
                if message.get("best_score") is not None:
                    st.caption(
                        f"Top similarity score: `{message['best_score']:.4f}` "
                        f"(Threshold: `{message['threshold']:.2f}`)"
                    )
                _render_retrieved_records(message)
            else:
                st.markdown(message["content"])

    # Accept input from chat box or sample button
    user_input = st.chat_input("Ask a question about the dataset...")
    active_query = user_input or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if active_query is not None:
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching dataset and generating response..."):
                result = chatbot.ask(
                    question=active_query,
                    top_k=top_k,
                    threshold=similarity_threshold,
                )

            if result.error_message and not result.fallback_triggered:
                st.warning(result.error_message)

            st.markdown(result.answer)

            if result.retrieval is not None:
                st.caption(
                    f"Top similarity score: `{result.retrieval.best_score:.4f}` "
                    f"(Threshold: `{result.retrieval.threshold:.2f}`)"
                )

            serialized = _serialize_answer_for_history(result)
            _render_retrieved_records(serialized)
            st.session_state.messages.append(serialized)


if __name__ == "__main__":
    main()
