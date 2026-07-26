"""Credentials must not sit in the plaintext overrides file.

These tests exist because the failure they guard against is silent and severe: a
credential written to a world-readable JSON file stays exposed indefinitely, and
nothing in normal operation surfaces it.
"""

from __future__ import annotations

import json
import stat

from codeforge.config import (SECRET_FIELDS, load_overrides, load_settings,
                              overrides_path, save_overrides)
from codeforge.secret_store import (env_name, load_secrets, migrate_plaintext_secrets,
                                    save_secrets, secret_path)

SECRET = "github_token"
PLAIN = "llm_provider"


# ---------------- storage ---------------------------------------------------
def test_secrets_go_to_their_own_file_not_the_overrides(tmp_path):
    save_overrides(tmp_path, {SECRET: "ghp_example", PLAIN: "anthropic"})

    overrides = json.loads(overrides_path(tmp_path).read_text())
    assert PLAIN in overrides
    assert SECRET not in overrides, "credential landed in the plaintext file"

    stored = json.loads(secret_path(tmp_path).read_text())
    assert stored[SECRET] == "ghp_example"


def test_secret_file_is_owner_only(tmp_path):
    """0600 before content is written, so there is no window at the default umask."""
    save_secrets(tmp_path, {SECRET: "s3cret"}, SECRET_FIELDS)
    mode = stat.S_IMODE(secret_path(tmp_path).stat().st_mode)
    assert mode == 0o600, f"expected 0600, got {oct(mode)}"


def test_overrides_file_is_also_owner_only(tmp_path):
    save_overrides(tmp_path, {PLAIN: "openai"})
    mode = stat.S_IMODE(overrides_path(tmp_path).stat().st_mode)
    assert mode == 0o600, f"expected 0600, got {oct(mode)}"


def test_round_trip_through_load_overrides(tmp_path):
    save_overrides(tmp_path, {SECRET: "tok", PLAIN: "gemini"})
    merged = load_overrides(tmp_path)
    assert merged[SECRET] == "tok" and merged[PLAIN] == "gemini"


def test_settings_resolve_secrets_from_the_store(tmp_path):
    save_overrides(tmp_path, {SECRET: "tok-abc"})
    assert load_settings(data_dir=tmp_path).github_token == "tok-abc"


def test_empty_value_clears_a_credential(tmp_path):
    """An empty string is how the UI unconfigures an integration; storing "" would
    leave the connector looking configured."""
    save_secrets(tmp_path, {SECRET: "tok"}, SECRET_FIELDS)
    save_secrets(tmp_path, {SECRET: ""}, SECRET_FIELDS)
    assert SECRET not in json.loads(secret_path(tmp_path).read_text())
    assert SECRET not in load_overrides(tmp_path)


def test_saving_a_secret_preserves_unrelated_ones(tmp_path):
    save_secrets(tmp_path, {"github_token": "a", "smtp_password": "b"}, SECRET_FIELDS)
    save_secrets(tmp_path, {"github_token": "c"}, SECRET_FIELDS)
    stored = json.loads(secret_path(tmp_path).read_text())
    assert stored == {"github_token": "c", "smtp_password": "b"}


def test_saving_plain_settings_preserves_secrets(tmp_path):
    save_overrides(tmp_path, {SECRET: "keepme"})
    save_overrides(tmp_path, {PLAIN: "ollama"})
    assert load_overrides(tmp_path)[SECRET] == "keepme"


def test_non_editable_fields_are_still_rejected(tmp_path):
    save_overrides(tmp_path, {"data_dir": "/etc", PLAIN: "openai"})
    assert "data_dir" not in json.loads(overrides_path(tmp_path).read_text())


# ---------------- precedence ------------------------------------------------
def test_environment_wins_over_the_stored_file(tmp_path, monkeypatch):
    """Env vars keep credentials off disk entirely — the right answer for
    containers and CI, so they must take precedence."""
    save_secrets(tmp_path, {SECRET: "from-file"}, SECRET_FIELDS)
    monkeypatch.setenv(env_name(SECRET), "from-env")
    assert load_secrets(tmp_path, SECRET_FIELDS)[SECRET] == "from-env"
    assert load_overrides(tmp_path)[SECRET] == "from-env"


def test_missing_secrets_are_absent_not_empty(tmp_path):
    """An empty string would override a value supplied through the environment."""
    assert load_secrets(tmp_path, SECRET_FIELDS) == {}


# ---------------- migration -------------------------------------------------
def _legacy_file(tmp_path, extra=None):
    payload = {"llm_provider": "claude_local", "llm_model": "claude-opus-4-8",
               "github_token": "ghp_leaked", "smtp_password": "app-password",
               "claude_oauth_token": "sk-ant-oat01-leaked",
               "jira_api_token": "jira-leaked", "smtp_host": "smtp.gmail.com"}
    payload.update(extra or {})
    path = overrides_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


def test_existing_plaintext_secrets_are_relocated_on_load(tmp_path):
    """The reason this ships as code rather than a note in the changelog: real
    installs have live credentials in plaintext right now and nobody is going to
    re-enter them by hand."""
    original = _legacy_file(tmp_path)
    merged = load_overrides(tmp_path)

    remaining = json.loads(overrides_path(tmp_path).read_text())
    assert [k for k in remaining if k in SECRET_FIELDS] == []
    assert remaining["llm_provider"] == "claude_local"      # non-secrets untouched

    stored = json.loads(secret_path(tmp_path).read_text())
    for field in ("github_token", "smtp_password", "claude_oauth_token", "jira_api_token"):
        assert stored[field] == original[field]
        assert merged[field] == original[field]              # still resolvable


def test_migration_reports_what_it_moved(tmp_path):
    _legacy_file(tmp_path)
    moved = migrate_plaintext_secrets(tmp_path, overrides_path(tmp_path), SECRET_FIELDS)
    assert set(moved) == {"github_token", "smtp_password", "claude_oauth_token",
                          "jira_api_token"}


def test_migration_is_idempotent(tmp_path):
    _legacy_file(tmp_path)
    load_overrides(tmp_path)
    before = secret_path(tmp_path).read_text()
    assert migrate_plaintext_secrets(tmp_path, overrides_path(tmp_path), SECRET_FIELDS) == []
    assert secret_path(tmp_path).read_text() == before


def test_migration_does_not_clobber_an_already_stored_secret(tmp_path):
    """A stale plaintext copy must not overwrite the current credential."""
    save_secrets(tmp_path, {SECRET: "current"}, SECRET_FIELDS)
    _legacy_file(tmp_path, {SECRET: "stale"})
    migrate_plaintext_secrets(tmp_path, overrides_path(tmp_path), SECRET_FIELDS)
    assert json.loads(secret_path(tmp_path).read_text())[SECRET] == "current"


def test_migration_on_a_clean_install_does_nothing(tmp_path):
    assert migrate_plaintext_secrets(tmp_path, overrides_path(tmp_path), SECRET_FIELDS) == []
    assert not secret_path(tmp_path).exists()


def test_corrupt_files_are_ignored_not_fatal(tmp_path):
    """A malformed file must not stop the server from starting."""
    overrides_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    overrides_path(tmp_path).write_text("{ not json")
    assert load_overrides(tmp_path) == {}

    secret_path(tmp_path).write_text("also not json")
    assert load_secrets(tmp_path, SECRET_FIELDS) == {}


# ---------------- the API still never echoes secrets ------------------------
def test_api_settings_never_returns_secret_values(client, container):
    """Unchanged behaviour, re-asserted here: the storage move must not have
    opened a new path for a credential to reach a response body."""
    save_overrides(container.settings.data_dir, {"github_token": "ghp_do_not_leak"})
    body = client.get("/api/settings").json()
    assert "ghp_do_not_leak" not in json.dumps(body)
    for field in SECRET_FIELDS:
        assert field not in body


def test_saving_a_key_through_the_api_does_not_write_plaintext(client, container):
    data_dir = container.settings.data_dir
    r = client.put("/api/settings/embeddings",
                   json={"provider": "openai", "model": "text-embedding-3-large",
                         "api_key": "sk-should-not-be-plaintext"})
    assert r.status_code == 200
    raw = overrides_path(data_dir).read_text() if overrides_path(data_dir).exists() else ""
    assert "sk-should-not-be-plaintext" not in raw
    assert json.loads(secret_path(data_dir).read_text())["openai_api_key"] \
        == "sk-should-not-be-plaintext"
