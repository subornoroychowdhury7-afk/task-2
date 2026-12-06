"""Optional HMAC authentication for serialized recommender artifact manifests."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

SIGNATURE_FIELD = "signature"
SIGNATURE_ALGORITHM = "HMAC-SHA256"


def _key_bytes(key: str | bytes) -> bytes:
    value = key.encode("utf-8") if isinstance(key, str) else key
    if len(value) < 32:
        raise ValueError("Artifact signing key must contain at least 32 bytes.")
    return value


def _canonical_payload(metadata: dict[str, Any]) -> bytes:
    unsigned = dict(metadata)
    unsigned.pop(SIGNATURE_FIELD, None)
    return json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sign_metadata_file(metadata_path: str | Path, key: str | bytes) -> dict[str, Any]:
    """Sign metadata.json in place using a secret stored outside the artifact bundle."""
    path = Path(metadata_path)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Artifact metadata must be a JSON object.")
    secret = _key_bytes(key)
    digest = hmac.new(secret, _canonical_payload(metadata), hashlib.sha256).hexdigest()
    metadata[SIGNATURE_FIELD] = {"algorithm": SIGNATURE_ALGORITHM, "value": digest}
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def verify_manifest_signature(metadata: dict[str, Any], key: str | bytes) -> None:
    """Verify the metadata signature before any pickle/joblib deserialization."""
    if not isinstance(metadata, dict):
        raise ValueError("Artifact metadata must be a JSON object.")
    signature = metadata.get(SIGNATURE_FIELD)
    if not isinstance(signature, dict) or signature.get("algorithm") != SIGNATURE_ALGORITHM:
        raise ValueError("Artifact manifest is unsigned or uses an unsupported signature algorithm.")
    supplied = signature.get("value")
    if not isinstance(supplied, str) or len(supplied) != 64:
        raise ValueError("Artifact manifest signature is malformed.")
    expected = hmac.new(_key_bytes(key), _canonical_payload(metadata), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(supplied, expected):
        raise ValueError("Artifact manifest signature verification failed.")
