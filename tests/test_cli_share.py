"""`codeforge share create|list|revoke` — the CLI surface over ShareService
(codeforge/shares.py), which previously had no CLI: minting a client link
meant hand-writing curl against /api/shares.

Each test points CODEFORGE_DATA_DIR at the same on-disk data dir the
`container`/`settings` fixtures use, so a share created through the `container`
fixture (or through one `codeforge.cli.main()` call) is visible to the next
`main()` call — exactly like two real `codeforge` invocations against the same
--data-dir would be. Settings() defaults to the mock LLM / local embedder /
sqlite backends, so this needs no network and no real container fixture at all
for most cases.
"""

from __future__ import annotations

import os

import pytest

from codeforge import cli


@pytest.fixture(autouse=True)
def _isolated_data_dir(monkeypatch, tmp_path):
    """Every CLI command in this file resolves CODEFORGE_DATA_DIR itself
    (same as a real terminal session), so point it at a scratch dir instead
    of wiring --data-dir through every single invocation."""
    monkeypatch.setenv("CODEFORGE_DATA_DIR", str(tmp_path / "clidata"))
    yield


def test_share_create_prints_url_embed_and_one_time_token(capsys):
    rc = cli.main(["share", "create", "--label", "Acme docs", "--kb-scope", "org"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "share created:" in out
    assert "url:" in out and "/s/cfs_" in out
    assert "embed:" in out and "<script" in out and "async" in out
    assert "token:" in out
    assert "shown exactly once" in out
    assert "only its SHA-256 hash is" in out


def test_share_create_requires_a_grant(capsys):
    rc = cli.main(["share", "create", "--label", "Nothing granted"])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_share_create_rejects_unknown_repo(capsys):
    rc = cli.main(["share", "create", "--label", "x", "--repo", "nope-repo-id"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_share_create_no_leads_flag_does_not_crash_either_way(capsys):
    """--no-leads must work whether or not ShareService.create() has grown a
    capture_leads keyword yet (a concurrent change was landing it alongside
    this CLI). Either way the command succeeds and mints a usable link."""
    rc = cli.main(["share", "create", "--label", "No leads",
                   "--kb-scope", "org", "--no-leads"])
    assert rc == 0
    assert "/s/cfs_" in capsys.readouterr().out


def test_share_list_reports_no_shares_when_empty(capsys):
    rc = cli.main(["share", "list"])
    assert rc == 0
    assert "no shares." in capsys.readouterr().out


def test_share_list_shows_created_shares(capsys):
    cli.main(["share", "create", "--label", "Acme docs", "--kb-scope", "org"])
    cli.main(["share", "create", "--label", "Beta docs", "--kb-scope", "team"])
    capsys.readouterr()  # discard create-command output

    rc = cli.main(["share", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 3           # header + 2 rows
    assert "Acme docs" in out and "Beta docs" in out
    assert "kb:org" in out and "kb:team" in out
    # the list surface never prints a live token (same guarantee as the API)
    assert "cfs_" not in out


def test_share_revoke_unknown_id_is_a_nonzero_exit(capsys):
    rc = cli.main(["share", "revoke", "does-not-exist"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_share_revoke_confirms_and_persists(capsys):
    cli.main(["share", "create", "--label", "To revoke", "--kb-scope", "org"])
    out = capsys.readouterr().out
    share_id = out.splitlines()[0].split(":")[1].strip().split()[0]

    rc = cli.main(["share", "revoke", share_id])
    assert rc == 0
    assert f"revoked share {share_id}" in capsys.readouterr().out

    # persisted: a fresh CLI invocation (== a fresh Container against the
    # same data dir) sees it as revoked
    cli.main(["share", "list"])
    listing = capsys.readouterr().out
    row = next(ln for ln in listing.splitlines() if share_id in ln)
    assert "True" in row


def test_share_with_no_subcommand_is_a_usage_error(capsys):
    rc = cli.main(["share"])
    assert rc == 1
    assert "usage: codeforge share" in capsys.readouterr().err


def test_share_create_falls_back_to_a_composed_embed_snippet_when_absent(capsys):
    """As of this checkout, ShareService.create() returns no embed snippet of
    its own (a concurrent change may add one later) — the CLI must compose
    `<script src=".../embed/<token>.js" async></script>` itself rather than
    omitting the embed line."""
    from codeforge.container import Container
    container = Container()
    probe = container.shares.create("probe", kb_scope="org")
    assert "embed_snippet" not in probe and "embed" not in probe

    cli.main(["share", "create", "--label", "Embed check", "--kb-scope", "org"])
    out = capsys.readouterr().out
    token = out.split("token: ", 1)[1].splitlines()[0].strip()
    embed_line = next(ln for ln in out.splitlines() if ln.startswith("embed:"))
    assert embed_line == (
        f'embed: <script src="{container.public_url(f"/embed/{token}.js")}" '
        f'async></script>')
