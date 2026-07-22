"""Composition root / dependency-injection container.

Constructs every adapter and service exactly once and holds them together. Built at
startup and stored on ``app.state.container``; request handlers pull collaborators from
here via ``api.deps``. Centralizing construction keeps wiring in one place and makes the
dependency graph explicit and testable (a test can build a container with fakes).
"""

from __future__ import annotations

from dataclasses import dataclass

from config.runtime import RuntimeConfig
from config.settings import Settings
from core.logging import get_logger
from embeddings.base import EmbeddingModel
from embeddings.factory import create_embedding_model
from llm.base import LLMClient
from llm.factory import create_llm_client
from loaders import build_loader_registry
from loaders.registry import LoaderRegistry
from ocr import create_ocr_engine
from prompts.builder import PromptBuilder
from repositories.database import Database
from repositories.documents import DocumentRepository
from repositories.settings import SettingsRepository
from retrieval.decomposer import QueryDecomposer
from retrieval.reranker import create_reranker
from retrieval.retriever import HybridRetriever, Retriever, VectorRetriever
from services.chat import ChatService
from services.conversation import ConversationStore
from services.documents_service import DocumentsService
from services.ingestion import IngestionService
from services.metrics import MetricsRegistry
from services.progress import ProgressBroker
from services.settings_service import SettingsService
from services.upload import UploadValidator
from vectorstore.base import VectorStore
from vectorstore.factory import create_vector_store

log = get_logger("container")


@dataclass
class AppContainer:
    settings: Settings
    runtime: RuntimeConfig
    database: Database
    documents_repo: DocumentRepository
    settings_repo: SettingsRepository
    embedder: EmbeddingModel
    vector_store: VectorStore
    llm: LLMClient
    loaders: LoaderRegistry
    prompt_builder: PromptBuilder
    broker: ProgressBroker
    metrics: MetricsRegistry
    upload_validator: UploadValidator
    conversations: ConversationStore
    ingestion_service: IngestionService
    chat_service: ChatService
    settings_service: SettingsService
    documents_service: DocumentsService


def build_container(
    settings: Settings,
    *,
    embedder: EmbeddingModel | None = None,
    llm: LLMClient | None = None,
) -> AppContainer:
    """Wire the full object graph from configuration.

    ``embedder``/``llm`` may be supplied to override the defaults (used by tests to inject
    fast, offline fakes); production passes neither and gets the real adapters.
    """
    runtime = RuntimeConfig.from_settings(settings)

    # Infrastructure adapters.
    database = Database(settings.database_url)
    ocr_engine = create_ocr_engine(settings)
    loaders = build_loader_registry(settings, ocr_engine)
    embedder = embedder or create_embedding_model(settings)
    vector_store = create_vector_store(settings)
    llm = llm or create_llm_client(settings)
    reranker = create_reranker(settings)

    # Repositories.
    documents_repo = DocumentRepository(database)
    settings_repo = SettingsRepository(database)

    # Cross-cutting singletons.
    broker = ProgressBroker()
    metrics = MetricsRegistry()
    conversations = ConversationStore()
    prompt_builder = PromptBuilder()
    upload_validator = UploadValidator(
        upload_dir=settings.upload_dir,
        allowed_extensions=settings.allowed_extensions,
        max_size_bytes=settings.max_upload_size_bytes,
    )
    retriever: Retriever
    if settings.retrieval__hybrid_enabled:
        retriever = HybridRetriever(
            embedder,
            vector_store,
            reranker=reranker,
            default_top_k=runtime.top_k,
            default_fetch_k=runtime.fetch_k,
            min_score=settings.retrieval__min_score,
            rrf_k=settings.retrieval__rrf_k,
        )
    else:
        retriever = VectorRetriever(
            embedder,
            vector_store,
            reranker=reranker,
            default_top_k=runtime.top_k,
            default_fetch_k=runtime.fetch_k,
            min_score=settings.retrieval__min_score,
        )
    decomposer = (
        QueryDecomposer(
            llm,
            runtime,
            enabled=True,
            min_chars=settings.retrieval__decompose_min_chars,
            max_subqueries=settings.retrieval__max_subqueries,
        )
        if settings.retrieval__decompose_enabled
        else None
    )

    # Use-case services.
    ingestion_service = IngestionService(
        loaders=loaders,
        embedder=embedder,
        vector_store=vector_store,
        documents=documents_repo,
        broker=broker,
        metrics=metrics,
        runtime=runtime,
    )
    chat_service = ChatService(
        retriever=retriever,
        prompt_builder=prompt_builder,
        llm=llm,
        conversations=conversations,
        metrics=metrics,
        runtime=runtime,
        decomposer=decomposer,
        max_context_chunks=settings.retrieval__max_context_chunks,
    )
    settings_service = SettingsService(settings_repo, runtime)
    documents_service = DocumentsService(
        documents=documents_repo, vector_store=vector_store, embedder=embedder
    )

    log.info("container.built")
    return AppContainer(
        settings=settings,
        runtime=runtime,
        database=database,
        documents_repo=documents_repo,
        settings_repo=settings_repo,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        loaders=loaders,
        prompt_builder=prompt_builder,
        broker=broker,
        metrics=metrics,
        upload_validator=upload_validator,
        conversations=conversations,
        ingestion_service=ingestion_service,
        chat_service=chat_service,
        settings_service=settings_service,
        documents_service=documents_service,
    )
