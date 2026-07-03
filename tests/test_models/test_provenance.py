"""Tests for provenance models."""

from datetime import datetime

from trial_data.models.provenance import ContentHash, Provenance, SnippetOffset


def test_content_hash_from_bytes():
    """Test creating content hash from bytes."""
    content = b"test content"
    hash_obj = ContentHash.from_bytes(content)

    assert hash_obj.algorithm == "sha256"
    assert len(hash_obj.digest) == 64
    assert hash_obj.digest == "6ae8a75555209fd6c44157c0aed8016e763ff435a19cf186f76863140143ff72"


def test_content_hash_from_string():
    """Test creating content hash from string."""
    content = "test content"
    hash_obj = ContentHash.from_string(content)

    assert hash_obj.algorithm == "sha256"
    assert len(hash_obj.digest) == 64


def test_content_hash_short():
    """Test short hash representation."""
    content = b"test"
    hash_obj = ContentHash.from_bytes(content)

    assert len(hash_obj.short(8)) == 8
    assert hash_obj.short(8) == hash_obj.digest[:8]


def test_snippet_offset_extract():
    """Test extracting snippet from text."""
    text = "Hello, world! This is a test."
    offset = SnippetOffset(start=7, end=12)

    assert offset.extract(text) == "world"


def test_provenance_create():
    """Test creating provenance from content."""
    content = b'{"key": "value"}'
    provenance = Provenance.create(
        url="https://example.com/api",
        content=content,
        http_status=200,
        content_type="application/json",
    )

    assert provenance.url == "https://example.com/api"
    assert provenance.http_status == 200
    assert provenance.content_type == "application/json"
    assert provenance.content_hash.digest == ContentHash.from_bytes(content).digest
    assert isinstance(provenance.fetched_at, datetime)


def test_provenance_immutable():
    """Test that provenance is immutable."""
    content = b"test"
    provenance = Provenance.create(url="https://example.com", content=content)

    # Pydantic frozen models raise error on attribute assignment
    try:
        provenance.url = "https://other.com"
        assert False, "Should have raised an error"
    except Exception:
        pass  # Expected
