"""End-to-end RAG Dataset Chatbot orchestrator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from src.data_loader import FileSource, LoadedDataset, load_dataset
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.llm import GroqAnswerGenerator, LLMStatus
from src.preprocessing import DocumentRecord, PreprocessingSummary, preprocess_dataset
from src.retriever import DatasetRetriever, FALLBACK_RESPONSE, RetrievalResult
from src.vector_store import FaissVectorStore

MEANINGFUL_CHAR_PATTERN = re.compile(r"[A-Za-z0-9]")


@dataclass
class ChatAnswer:
    """Complete structured response returned by DatasetChatbot.ask()."""

    question: str
    answer: str
    used_llm: bool
    fallback_triggered: bool
    retrieval_only_mode: bool
    error_message: str | None = None
    retrieval: RetrievalResult | None = None


class DatasetChatbot:
    """Manages dataset indexing, vector retrieval, fallback gating, and Groq LLM answers."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        llm_generator: GroqAnswerGenerator | None = None,
        default_top_k: int = 3,
        default_threshold: float = 0.35,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=embedding_model_name,
            device="cpu",
        )
        self.vector_store = FaissVectorStore()
        self.retriever = DatasetRetriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
            default_threshold=default_threshold,
        )
        self.llm = llm_generator or GroqAnswerGenerator()

        self.loaded_dataset: LoadedDataset | None = None
        self.records: list[DocumentRecord] = []
        self.summary: PreprocessingSummary | None = None

    @property
    def is_indexed(self) -> bool:
        """Return True when a dataset has been processed and indexed in FAISS."""
        return self.vector_store.is_ready and len(self.records) > 0

    def get_llm_status(self) -> LLMStatus:
        """Return non-sensitive Groq API status."""
        return self.llm.get_status()

    def load_and_index(
        self,
        file_source: FileSource,
        filename: str | None = None,
        required_columns: Sequence[str] | None = None,
    ) -> PreprocessingSummary:
        """Load, preprocess, embed once, and index a CSV or JSON dataset."""
        loaded = load_dataset(
            file_source=file_source,
            filename=filename,
            required_columns=required_columns,
        )
        records, summary = preprocess_dataset(loaded)
        texts = [rec.searchable_text for rec in records]
        embeddings = self.embedding_model.embed_documents(texts)

        self.vector_store.build_index(embeddings=embeddings, records=records)
        self.loaded_dataset = loaded
        self.records = records
        self.summary = summary
        return summary

    @staticmethod
    def is_valid_question(question: str | None) -> bool:
        """Check whether user input is non-empty and contains alphanumeric content."""
        if not isinstance(question, str):
            return False
        stripped = question.strip()
        if len(stripped) < 2:
            return False
        return bool(MEANINGFUL_CHAR_PATTERN.search(stripped))

    def ask(
        self,
        question: str | None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> ChatAnswer:
        """Answer a user question strictly using the indexed dataset."""
        if not self.is_indexed:
            raise RuntimeError("No dataset is currently indexed. Load a dataset first.")

        if not self.is_valid_question(question):
            return ChatAnswer(
                question=str(question or ""),
                answer=FALLBACK_RESPONSE,
                used_llm=False,
                fallback_triggered=True,
                retrieval_only_mode=False,
                error_message="Please enter a valid non-empty question.",
                retrieval=None,
            )

        cleaned_question = question.strip()
        retrieval = self.retriever.retrieve(
            query=cleaned_question,
            top_k=top_k,
            threshold=threshold,
        )

        # Hallucination gate: do NOT call Groq if retrieval similarity is below threshold
        if not retrieval.has_sufficient_context:
            return ChatAnswer(
                question=cleaned_question,
                answer=FALLBACK_RESPONSE,
                used_llm=False,
                fallback_triggered=True,
                retrieval_only_mode=False,
                retrieval=retrieval,
            )

        llm_response = self.llm.generate_answer(
            question=cleaned_question,
            context_text=retrieval.context_text,
        )

        # If Groq is unconfigured or failed, never pretend an LLM answer was generated
        if not llm_response.used_llm:
            top_match = retrieval.matched_records[0]
            retrieval_summary = (
                f"LLM generation unavailable ({llm_response.error_message})\n\n"
                f"**Retrieval-Only Mode — Top Matching Record "
                f"({top_match.record.row_id}, Similarity: {top_match.score:.3f}):**\n"
                f"{top_match.record.searchable_text}"
            )
            return ChatAnswer(
                question=cleaned_question,
                answer=retrieval_summary,
                used_llm=False,
                fallback_triggered=False,
                retrieval_only_mode=True,
                error_message=llm_response.error_message,
                retrieval=retrieval,
            )

        final_text = llm_response.text.strip() or FALLBACK_RESPONSE
        return ChatAnswer(
            question=cleaned_question,
            answer=final_text,
            used_llm=True,
            fallback_triggered=(final_text == FALLBACK_RESPONSE),
            retrieval_only_mode=False,
            retrieval=retrieval,
        )
