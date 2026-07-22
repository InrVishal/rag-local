"""FastAPI dependency providers.

Dependencies resolve shared resources from ``app.state.container`` (populated during the
app lifespan) rather than importing module-level singletons. This makes handlers trivially
testable — a test builds an app with a container of fakes — and keeps expensive resources
created exactly once.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from config import Settings
from core.container import AppContainer
from services.chat import ChatService
from services.documents_service import DocumentsService
from services.ingestion import IngestionService
from services.metrics import MetricsRegistry
from services.progress import ProgressBroker
from services.settings_service import SettingsService


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
ContainerDep = Annotated[AppContainer, Depends(get_container)]


def get_ingestion_service(container: ContainerDep) -> IngestionService:
    return container.ingestion_service


def get_chat_service(container: ContainerDep) -> ChatService:
    return container.chat_service


def get_documents_service(container: ContainerDep) -> DocumentsService:
    return container.documents_service


def get_settings_service(container: ContainerDep) -> SettingsService:
    return container.settings_service


def get_broker(container: ContainerDep) -> ProgressBroker:
    return container.broker


def get_metrics(container: ContainerDep) -> MetricsRegistry:
    return container.metrics


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
DocumentsServiceDep = Annotated[DocumentsService, Depends(get_documents_service)]
SettingsServiceDep = Annotated[SettingsService, Depends(get_settings_service)]
BrokerDep = Annotated[ProgressBroker, Depends(get_broker)]
MetricsDep = Annotated[MetricsRegistry, Depends(get_metrics)]
