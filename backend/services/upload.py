"""Upload validation and safe storage.

Security-relevant entrypoint: everything a user sends passes through here. We enforce
size, extension, and content-signature (magic-byte) checks, sanitize the filename, and
store the bytes under a generated id so a hostile filename can never influence the path.
Uploaded files are treated strictly as data and are never executed.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from core.exceptions import UnsupportedDocumentError, UploadTooLargeError, ValidationError
from core.logging import get_logger
from models.documents import FileType

log = get_logger("upload")

# Content signatures (magic bytes) per extension family. Text formats are validated by
# attempting a decode rather than by signature.
_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK\x03\x04"  # .docx is a zip container
_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]")


@dataclass(frozen=True)
class ValidatedUpload:
    """Result of validating an upload's bytes, before anything is written to disk.

    Carries the content hash so the caller can dedup against already-indexed documents
    without ever persisting a byte-identical duplicate.
    """

    document_id: str
    original_filename: str
    extension: str
    file_type: FileType
    size_bytes: int
    content_hash: str


@dataclass(frozen=True)
class StoredUpload:
    document_id: str
    original_filename: str
    stored_path: Path
    file_type: FileType
    size_bytes: int
    content_hash: str


def sanitize_filename(filename: str) -> str:
    """Reduce an arbitrary client filename to a safe, path-free base name."""
    base = Path(filename).name  # strip any directory components
    base = _UNSAFE_CHARS.sub("_", base).strip("._ ") or "document"
    return base[:200]


class UploadValidator:
    def __init__(
        self,
        *,
        upload_dir: Path,
        allowed_extensions: list[str],
        max_size_bytes: int,
    ) -> None:
        self._upload_dir = upload_dir
        self._allowed = {e.lower() for e in allowed_extensions}
        self._max_size = max_size_bytes

    def validate(self, *, filename: str, content: bytes) -> ValidatedUpload:
        """Run all safety checks and compute the content hash — without writing to disk.

        Split from :meth:`persist` so the caller can look up the hash and skip storing a
        byte-identical duplicate entirely (no wasted disk, no re-embedding).
        """
        safe_name = sanitize_filename(filename)
        extension = Path(safe_name).suffix.lower()

        self._check_extension(safe_name, extension)
        self._check_size(len(content), safe_name)
        self._check_signature(extension, content, safe_name)

        return ValidatedUpload(
            document_id=uuid.uuid4().hex,
            original_filename=safe_name,
            extension=extension,
            file_type=FileType.from_extension(extension),
            size_bytes=len(content),
            content_hash=hashlib.sha256(content).hexdigest(),
        )

    def persist(self, validated: ValidatedUpload, content: bytes) -> StoredUpload:
        """Write validated bytes to disk under the generated id."""
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = self._upload_dir / f"{validated.document_id}{validated.extension}"
        stored_path.write_bytes(content)

        log.info(
            "upload.stored",
            document_id=validated.document_id,
            filename=validated.original_filename,
            size_bytes=validated.size_bytes,
            file_type=validated.file_type.value,
            content_hash=validated.content_hash,
        )
        return StoredUpload(
            document_id=validated.document_id,
            original_filename=validated.original_filename,
            stored_path=stored_path,
            file_type=validated.file_type,
            size_bytes=validated.size_bytes,
            content_hash=validated.content_hash,
        )

    def validate_and_store(self, *, filename: str, content: bytes) -> StoredUpload:
        """Validate then persist in one step (convenience for callers that don't dedup)."""
        return self.persist(self.validate(filename=filename, content=content), content)

    # -- checks -------------------------------------------------------------------

    def _check_extension(self, filename: str, extension: str) -> None:
        if not extension:
            raise ValidationError("File has no extension.", details={"filename": filename})
        if extension not in self._allowed:
            raise UnsupportedDocumentError(
                f"File type '{extension}' is not allowed.",
                details={"filename": filename, "allowed": sorted(self._allowed)},
            )

    def _check_size(self, size: int, filename: str) -> None:
        if size == 0:
            raise ValidationError("Uploaded file is empty.", details={"filename": filename})
        if size > self._max_size:
            raise UploadTooLargeError(
                f"File exceeds the maximum size of {self._max_size // (1024 * 1024)} MB.",
                details={"filename": filename, "size_bytes": size, "limit_bytes": self._max_size},
            )

    def _check_signature(self, extension: str, content: bytes, filename: str) -> None:
        """Verify the bytes match the claimed extension (defense against spoofing)."""
        if extension == ".pdf" and not content.startswith(_PDF_MAGIC):
            raise _mismatch(filename, "PDF")
        if extension == ".docx" and not content.startswith(_ZIP_MAGIC):
            raise _mismatch(filename, "DOCX")
        if extension in _TEXT_EXTENSIONS and not _looks_like_text(content):
            raise _mismatch(filename, "text")


def _mismatch(filename: str, expected: str) -> UnsupportedDocumentError:
    return UnsupportedDocumentError(
        f"File content does not match its extension (expected a {expected} file).",
        details={"filename": filename},
    )


def _looks_like_text(content: bytes) -> bool:
    sample = content[:4096]
    if b"\x00" in sample:  # NUL byte strongly indicates binary
        return False
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            sample.decode(encoding)
            return True
        except UnicodeDecodeError:
            continue
    return False
