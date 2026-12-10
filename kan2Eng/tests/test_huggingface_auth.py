from kannada_lens.huggingface import auth_kwargs, token_is_configured


def test_hf_token_is_forwarded_explicitly(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    assert auth_kwargs() == {"token": "test-token"}
    assert token_is_configured()


def test_legacy_token_is_supported_without_exposing_missing_values(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "legacy-test-token")
    assert auth_kwargs() == {"token": "legacy-test-token"}

    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN")
    assert auth_kwargs() == {}
    assert not token_is_configured()
