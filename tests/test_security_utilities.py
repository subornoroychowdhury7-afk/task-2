from __future__ import annotations

import json

import pytest

from api_protection import ApiProtector, is_loopback_host
from artifact_signing import sign_metadata_file, verify_manifest_signature


def test_artifact_manifest_signature_detects_tampering(tmp_path) -> None:
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"artifact_version": "2.2", "file_checksums": {"x": "abc"}}))
    key = "k" * 48

    signed = sign_metadata_file(metadata_path, key)
    verify_manifest_signature(signed, key)

    tampered = dict(signed)
    tampered["artifact_version"] = "2.3"
    with pytest.raises(ValueError, match="signature verification failed"):
        verify_manifest_signature(tampered, key)


def test_artifact_manifest_signature_rejects_short_keys() -> None:
    with pytest.raises(ValueError, match="at least 32 bytes"):
        verify_manifest_signature({"signature": {"algorithm": "HMAC-SHA256", "value": "0" * 64}}, "short")


def test_api_protector_requires_bearer_token_when_configured() -> None:
    token = "t" * 48
    protector = ApiProtector(token=token, limit_per_minute=3)

    assert protector.authorize(None, "127.0.0.1")[0] == 401
    assert protector.authorize(f"Bearer {token}", "127.0.0.1")[0] == 200


def test_api_protector_enforces_sliding_window_limit() -> None:
    ticks = iter([0.0, 1.0, 2.0, 61.0])
    protector = ApiProtector(limit_per_minute=2, window_seconds=60, clock=lambda: next(ticks))

    assert protector.authorize(None, "192.0.2.1")[0] == 200
    assert protector.authorize(None, "192.0.2.1")[0] == 200
    assert protector.authorize(None, "192.0.2.1")[0] == 429
    assert protector.authorize(None, "192.0.2.1")[0] == 200


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_host_detection(host: str) -> None:
    assert is_loopback_host(host)


def test_public_host_is_not_treated_as_loopback() -> None:
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("192.0.2.12")
