"""Provenance and content-addressing models."""

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ContentHash(BaseModel):
    """SHA-256 content hash for deduplication and integrity."""

    model_config = ConfigDict(frozen=True)

    algorithm: Literal["sha256"] = "sha256"
    digest: str = Field(..., pattern=r"^[a-f0-9]{64}$")

    @classmethod
    def from_bytes(cls, content: bytes) -> "ContentHash":
        """Create hash from content bytes."""
        return cls(digest=hashlib.sha256(content).hexdigest())

    @classmethod
    def from_string(cls, content: str) -> "ContentHash":
        """Create hash from string content."""
        return cls.from_bytes(content.encode("utf-8"))

    def __str__(self) -> str:
        return self.digest

    def short(self, length: int = 8) -> str:
        """Return truncated hash for display/filenames."""
        return self.digest[:length]


class SnippetOffset(BaseModel):
    """Character offsets for extracted text within a document."""

    model_config = ConfigDict(frozen=True)

    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    unit: Literal["bytes", "chars"] = "chars"

    def extract(self, text: str) -> str:
        """Extract the snippet from text."""
        return text[self.start : self.end]


class Provenance(BaseModel):
    """Full provenance tracking for any fetched content."""

    model_config = ConfigDict(frozen=True)

    url: str
    fetched_at: datetime
    content_hash: ContentHash
    http_status: int = Field(200, ge=100, lt=600)
    etag: str | None = None
    last_modified: str | None = None
    content_type: str | None = None
    snippet_offsets: list[SnippetOffset] | None = None

    @classmethod
    def create(
        cls,
        url: str,
        content: bytes,
        http_status: int = 200,
        etag: str | None = None,
        last_modified: str | None = None,
        content_type: str | None = None,
    ) -> "Provenance":
        """Create provenance from fetched content."""
        return cls(
            url=url,
            fetched_at=datetime.utcnow(),
            content_hash=ContentHash.from_bytes(content),
            http_status=http_status,
            etag=etag,
            last_modified=last_modified,
            content_type=content_type,
        )


class RawFetch(BaseModel):
    """A raw fetched document with provenance and content."""

    provenance: Provenance
    content: bytes
    source_type: str  # e.g., "clinicaltrials", "sec_edgar", "openalex"

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def to_storage_dict(self) -> dict:
        """Convert to dict for JSON storage (base64 encoding content)."""
        import base64

        return {
            "provenance": self.provenance.model_dump(mode="json"),
            "content_base64": base64.b64encode(self.content).decode("ascii"),
            "source_type": self.source_type,
        }

    @classmethod
    def from_storage_dict(cls, data: dict) -> "RawFetch":
        """Load from storage dict."""
        import base64

        return cls(
            provenance=Provenance(**data["provenance"]),
            content=base64.b64decode(data["content_base64"]),
            source_type=data["source_type"],
        )
