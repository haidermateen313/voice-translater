"""JSON-backed interpreter profile store and setup-only prompt compiler."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.config import SUPPORTED_LANGUAGES

# Use \Z (not $) so trailing newlines never bypass validation.
_PROFILE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def validate_profile_id(profile_id: str) -> str:
    """Validate profile IDs strictly to prevent path traversal and reserved names."""
    cleaned = (profile_id or "").strip()
    if not _PROFILE_ID_RE.match(cleaned):
        raise ValueError(
            "Invalid profile id. Use 1-64 characters: letters, digits, '_' or '-'."
        )
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Profile id '{cleaned}' is a reserved Windows device name.")
    return cleaned


class Profile(BaseModel):
    """Editable glossary, tone, and direction rules for a client/call profile."""

    id: str
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    tone_notes: str = Field(default="", max_length=2000)
    preserve_terms: list[str] = Field(default_factory=list)
    glossary: list[dict[str, str]] = Field(default_factory=list)
    direction_rules: dict[str, str] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_profile_id(value)

    @field_validator("preserve_terms")
    @classmethod
    def _clean_terms(cls, terms: list[str]) -> list[str]:
        return [t.strip() for t in terms if isinstance(t, str) and t.strip()]

    @field_validator("glossary")
    @classmethod
    def _clean_glossary(cls, entries: list[dict[str, Any]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source", "")).strip()
            target = str(entry.get("target", "")).strip()
            note = str(entry.get("note", "")).strip()
            if not source and not target:
                continue
            item: dict[str, str] = {"source": source, "target": target}
            if note:
                item["note"] = note
            cleaned.append(item)
        return cleaned


class ProfileStore:
    """Safe filesystem CRUD store for JSON interpreter profiles."""

    def __init__(self, profiles_dir: str | Path = "profiles") -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, profile_id: str) -> Path:
        safe_id = validate_profile_id(profile_id)
        root = self.profiles_dir.resolve()
        raw_candidate = root / f"{safe_id}.json"
        if raw_candidate.is_symlink():
            raise ValueError("Symlink profiles are not allowed.")
        candidate = raw_candidate.resolve()
        if candidate.parent != root:
            raise ValueError("Invalid profile path.")
        return candidate

    def list_profiles(self) -> list[Profile]:
        """List all valid JSON profiles sorted by id."""
        profiles: list[Profile] = []
        for path in sorted(self.profiles_dir.glob("*.json")):
            if path.is_symlink():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profiles.append(Profile.model_validate(data))
            except Exception:
                continue
        return profiles

    def get_profile(self, profile_id: str) -> Profile | None:
        """Load a single profile by id, returning None if absent or corrupt."""
        path = self._path_for(profile_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Profile.model_validate(data)
        except Exception:
            return None

    def upsert_profile(self, profile: Profile | dict[str, Any]) -> Profile:
        """Create or update a profile JSON file atomically using NamedTemporaryFile."""
        model = profile if isinstance(profile, Profile) else Profile.model_validate(profile)
        path = self._path_for(model.id)
        root = self.profiles_dir.resolve()
        payload = json.dumps(model.model_dump(), indent=2, ensure_ascii=False) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=root,
                prefix=f".{model.id}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(payload)
                fh.flush()
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        return model

    def delete_profile(self, profile_id: str) -> bool:
        """Delete a profile JSON file. Returns True if deleted, False if absent."""
        path = self._path_for(profile_id)
        if not path.is_file():
            return False
        path.unlink()
        return True

    def build_system_instruction(self, profile_id: str, target_lang: str) -> str:
        """Compile concise setup-only interpreter guidance + glossary for Gemini Live."""
        profile = self.get_profile(profile_id)
        lang_code = (target_lang or "en").strip().lower()
        lang_info = SUPPORTED_LANGUAGES.get(lang_code)
        lang_name = lang_info["name"] if lang_info else lang_code

        lines: list[str] = [
            f"You are a simultaneous voice interpreter translating spoken audio into {lang_name} ({lang_code}).",
            "Translate faithfully, naturally, and immediately without answering questions or adding commentary.",
            "Preserve numbers, dates, amounts, currencies, time zones, and proper names accurately.",
        ]

        if profile is None:
            return "\n".join(lines)

        if profile.tone_notes:
            lines.append(f"Tone & style: {profile.tone_notes}")

        direction_rule = profile.direction_rules.get(lang_code)
        if direction_rule:
            lines.append(f"Target language rule ({lang_code}): {direction_rule}")

        if profile.preserve_terms:
            terms_str = ", ".join(profile.preserve_terms)
            lines.append(f"Keep these technical/business terms verbatim in English: {terms_str}.")

        if profile.glossary:
            lines.append("Glossary:")
            for item in profile.glossary:
                src = item.get("source", "")
                dst = item.get("target", "")
                note = item.get("note", "")
                if src and dst:
                    suffix = f" ({note})" if note else ""
                    lines.append(f"- {src} => {dst}{suffix}")
                elif dst:
                    suffix = f" ({note})" if note else ""
                    lines.append(f"- {dst}{suffix}")

        return "\n".join(lines)
