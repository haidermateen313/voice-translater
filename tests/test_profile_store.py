"""Unit tests for backend.profile_store."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.profile_store import Profile, ProfileStore


def test_profile_store_crud_and_prompt_compilation(tmp_path: Path):
    store = ProfileStore(tmp_path)
    assert store.list_profiles() == []

    profile = Profile(
        id="acme_usa",
        name="Acme USA",
        description="Client profile",
        tone_notes="Warm, clear American business English.",
        preserve_terms=["API", "invoice", "milestone"],
        glossary=[{"source": "بل", "target": "invoice", "note": "B2B term"}],
        direction_rules={"en": "Use concise US English."},
    )
    saved = store.upsert_profile(profile)
    assert saved.id == "acme_usa"

    loaded = store.get_profile("acme_usa")
    assert loaded is not None
    assert loaded.name == "Acme USA"
    assert len(store.list_profiles()) == 1

    prompt = store.build_system_instruction("acme_usa", "en")
    assert "English (US)" in prompt
    assert "Warm, clear American business English." in prompt
    assert "API, invoice, milestone" in prompt
    assert "بل => invoice (B2B term)" in prompt
    assert "Use concise US English." in prompt

    assert store.delete_profile("acme_usa") is True
    assert store.delete_profile("acme_usa") is False
    assert store.get_profile("acme_usa") is None


def test_profile_store_blocks_path_traversal(tmp_path: Path):
    store = ProfileStore(tmp_path)
    with pytest.raises(ValueError):
        store.get_profile("../secret")
    with pytest.raises(ValueError):
        store.upsert_profile(
            {
                "id": "..\\evil",
                "name": "Bad",
            }
        )
    with pytest.raises(ValueError):
        store.delete_profile("foo/bar")


def test_all_shipped_profiles_load_cleanly():
    repo_profiles = Path(__file__).resolve().parent.parent / "profiles"
    store = ProfileStore(repo_profiles)
    ids = {p.id for p in store.list_profiles()}
    expected = {
        "default_client_call",
        "tech_meeting",
        "client_hunting_energetic",
        "sales_closing",
        "friendly_rapport",
        "executive_concise",
    }
    assert expected.issubset(ids)
    hunting_prompt = store.build_system_instruction("client_hunting_energetic", "en")
    assert "ROI" in hunting_prompt
    assert "energetic" in hunting_prompt.lower()
