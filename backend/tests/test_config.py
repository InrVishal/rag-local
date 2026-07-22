"""Unit tests for configuration parsing and derived helpers."""

from __future__ import annotations

from pathlib import Path

from config.settings import Environment, OCREngine, Settings, VectorStoreProvider


def test_defaults_are_production_sane() -> None:
    s = Settings(_env_file=None)
    assert s.embedding__model_name == "BAAI/bge-base-en-v1.5"
    assert s.vectorstore__provider is VectorStoreProvider.chroma
    assert s.ocr__engine is OCREngine.auto
    assert s.chunk_overlap < s.chunk_size
    assert s.retrieval__top_k <= s.retrieval__fetch_k


def test_max_upload_size_bytes_derivation() -> None:
    s = Settings(max_upload_size_mb=10, _env_file=None)
    assert s.max_upload_size_bytes == 10 * 1024 * 1024


def test_extensions_are_normalized_with_leading_dot() -> None:
    s = Settings(allowed_extensions=["PDF", ".Txt", "md"], _env_file=None)
    assert s.allowed_extensions == [".pdf", ".txt", ".md"]


def test_csv_env_values_are_split(monkeypatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://a.com, http://b.com")
    monkeypatch.setenv("OCR__LANGUAGES", "eng,deu")
    s = Settings(_env_file=None)
    assert s.cors_origins == ["http://a.com", "http://b.com"]
    assert s.ocr__languages == ["eng", "deu"]


def test_ensure_directories_creates_paths(tmp_path: Path) -> None:
    s = Settings(
        upload_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        logs_dir=tmp_path / "l",
        model_cache_dir=tmp_path / "m",
        _env_file=None,
    )
    s.ensure_directories()
    assert (tmp_path / "u").is_dir()
    assert (tmp_path / "c").is_dir()
    assert (tmp_path / "l").is_dir()
    assert (tmp_path / "m").is_dir()


def test_is_production_flag() -> None:
    assert Settings(environment=Environment.production, _env_file=None).is_production
    assert not Settings(environment=Environment.development, _env_file=None).is_production
