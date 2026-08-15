"""Local folders as knowledge sources: the allowlist, the walk, the gates.

Two things are asserted here that a "does it index files?" test would miss, and
both are the reason this source exists rather than `ingest_folder` being called
on a timer:

* **The allowlist is a security control, so it is tested like one.** Not just
  "an allowed path works" but every escape: no roots configured at all, a
  sibling directory, `../` traversal, and a symlink pointing outside the root.
  The last two are why `resolve_local_root` resolves *before* comparing.
* **The incremental gates are asserted on the embedder, not on the summary.**
  A counting embedder is the only way to tell "skipped the work" from "did the
  work and reported the same numbers" — a re-sync that returns `unchanged: 12`
  while quietly re-embedding twelve files is the bug this design exists to
  prevent, and it is invisible from the outside.

Everything runs inline (`background=False`), so nothing sleeps or races.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codeforge.config import Settings
from codeforge.container import Container
from codeforge.sync.local_folder import LocalFolderSource, PathNotAllowed, resolve_local_root

# ------------------------------------------------------------------ fixtures

@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "handbook"
    (root / "onboarding").mkdir(parents=True)
    (root / "notes").mkdir()
    (root / "index.md").write_text("# Handbook\n\nThe company handbook root page.")
    (root / "onboarding" / "day-one.md").write_text(
        "# Day one\n\nCollect your laptop from IT and read the security policy.")
    (root / "notes" / "meeting.txt").write_text("Sprint planning notes for Q3.")
    (root / "notes" / "logo.png").write_bytes(b"\x89PNG not a document")
    return root


@pytest.fixture
def container(tmp_path: Path) -> Container:
    return Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0,
        knowledge_local_roots=str(tmp_path)))


class CountingEmbedder:
    """Wraps the real embedder and counts texts embedded. The only way to prove
    an incremental pass actually skipped work rather than repeating it."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.texts = 0

    name = property(lambda self: self.inner.name)
    dim = property(lambda self: self.inner.dim)

    def embed(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return self.inner.embed(texts)

    def embed_query(self, texts):
        return self.inner.embed_query(texts)


def make_source(container, path, **config):
    return container.syncs.create_source("Handbook", kind="local_folder",
                                         kb_scope="org", location=str(path),
                                         config=config)


def run(container, source_id):
    return container.syncs.start(source_id, background=False)


# ------------------------------------------------------------- the allowlist

def test_no_configured_roots_denies_everything(tmp_path):
    """Default-deny. An empty allowlist is not "allow all" — it is the shipped
    default, and getting this backwards would index anything on the box."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots="")
    with pytest.raises(PathNotAllowed) as exc:
        resolve_local_root(str(tmp_path), settings)
    # The error has to name the setting: an operator who hits this needs to know
    # which knob turns it on, not merely that they were refused.
    assert "knowledge_local_roots" in str(exc.value).lower()


def test_path_inside_a_root_is_allowed(tmp_path):
    allowed = tmp_path / "allowed"
    (allowed / "deep" / "deeper").mkdir(parents=True)
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots=str(allowed))
    assert resolve_local_root(str(allowed), settings) == allowed.resolve()
    assert resolve_local_root(str(allowed / "deep" / "deeper"),
                              settings) == (allowed / "deep" / "deeper").resolve()


def test_sibling_directory_is_denied(tmp_path):
    allowed, other = tmp_path / "allowed", tmp_path / "secrets"
    allowed.mkdir()
    other.mkdir()
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots=str(allowed))
    with pytest.raises(PathNotAllowed):
        resolve_local_root(str(other), settings)


def test_dot_dot_traversal_is_denied(tmp_path):
    """`resolve()` collapses `..` *before* the containment check. Checking the
    string first and resolving after is the classic version of this bug."""
    allowed, other = tmp_path / "allowed", tmp_path / "secrets"
    allowed.mkdir()
    other.mkdir()
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots=str(allowed))
    with pytest.raises(PathNotAllowed):
        resolve_local_root(str(allowed / ".." / "secrets"), settings)


def test_symlink_escaping_the_root_is_denied(tmp_path):
    """A symlink inside an allowed root pointing outside it must not widen the
    allowlist — otherwise anyone who can write into an indexed folder can index
    anything the server can read."""
    allowed, other = tmp_path / "allowed", tmp_path / "secrets"
    allowed.mkdir()
    other.mkdir()
    (other / "id_rsa").write_text("PRIVATE KEY")
    link = allowed / "escape"
    link.symlink_to(other, target_is_directory=True)
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots=str(allowed))
    with pytest.raises(PathNotAllowed):
        resolve_local_root(str(link), settings)


def test_multiple_roots_are_pathsep_separated(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        knowledge_local_roots=os.pathsep.join([str(a), str(b)]))
    assert resolve_local_root(str(b), settings) == b.resolve()


def test_api_ingest_folder_refuses_a_path_outside_the_roots(tmp_path):
    """The allowlist covers the *existing* one-shot endpoint too — that route is
    where the exposure actually was."""
    from fastapi.testclient import TestClient

    from codeforge.api.app import create_app
    allowed, other = tmp_path / "allowed", tmp_path / "secrets"
    allowed.mkdir()
    other.mkdir()
    (other / "notes.md").write_text("# secrets\n\nthe vault code is 1234")
    container = Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite", embedding_provider="local", llm_provider="mock",
        sync_interval_minutes=0, knowledge_local_roots=str(allowed)))
    client = TestClient(create_app(container))
    r = client.post("/api/knowledge/ingest-folder",
                    json={"scope": "org", "folder": str(other)})
    assert r.status_code == 422
    assert "outside" in r.json()["detail"]
    # And nothing leaked into the index as a side effect of being refused.
    assert container.knowledge.search("vault code") == []


def test_symlinks_are_not_followed_during_the_walk(tmp_path, docs):
    """Containment at registration is worthless if the walk itself follows a
    link out of the root."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# secret\n\nnot for the index")
    (docs / "link").symlink_to(outside, target_is_directory=True)
    (docs / "linked.md").symlink_to(outside / "secret.md")

    source = LocalFolderSource(docs.resolve())
    paths = {item.path for item in source.enumerate()}
    assert "link/secret.md" not in paths
    assert "linked.md" not in paths
    assert "index.md" in paths


# ---------------------------------------------------------------- the walk

def test_enumeration_is_recursive_and_skips_non_documents(docs):
    source = LocalFolderSource(docs.resolve())
    items = {item.path: item for item in source.enumerate()}
    assert set(items) == {"index.md", "onboarding/day-one.md", "notes/meeting.txt"}
    # .png has no extractor and is not a document format — skipped, not errored.
    assert all(item.version for item in items.values())
    # Keyed relative to the root: moving or remounting the folder must not
    # re-index every file as new.
    assert items["index.md"].external_id == "folder:index.md"


def test_include_and_exclude_patterns(docs):
    only_notes = LocalFolderSource(docs.resolve(), include_patterns=["notes/*"])
    assert {i.path for i in only_notes.enumerate()} == {"notes/meeting.txt"}

    no_notes = LocalFolderSource(docs.resolve(), exclude_patterns=["notes/*"])
    assert {i.path for i in no_notes.enumerate()} == {"index.md",
                                                     "onboarding/day-one.md"}

    # Excludes beat includes: the safe direction for a rule that says "never".
    both = LocalFolderSource(docs.resolve(), include_patterns=["notes/*"],
                             exclude_patterns=["notes/*"])
    assert list(both.enumerate()) == []


def test_files_over_the_size_cap_are_skipped(docs):
    (docs / "huge.md").write_text("x" * 5000)
    source = LocalFolderSource(docs.resolve(), max_file_kb=1)
    assert "huge.md" not in {i.path for i in source.enumerate()}


def test_code_is_excluded_unless_asked_for(docs):
    (docs / "app.py").write_text("def main():\n    return 1\n")
    assert "app.py" not in {i.path for i in LocalFolderSource(docs.resolve()).enumerate()}
    with_code = LocalFolderSource(docs.resolve(), include_code=True)
    assert "app.py" in {i.path for i in with_code.enumerate()}


# ------------------------------------------------------------ end-to-end sync

def test_sync_indexes_a_folder_and_the_content_is_retrievable(container, docs):
    source = make_source(container, docs)
    result = run(container, source.id)

    assert result["job"]["state"] == "completed"
    assert container.syncs.counts(source.id)["items"] == 3

    hits = container.knowledge.search_chunks("collect your laptop from IT",
                                             scopes=["org"], k=3)
    assert hits, "indexed content must be retrievable"
    assert any("day-one" in h["title"] for h in hits)


def test_citations_carry_the_file_title_and_url(container, docs):
    """The end the whole feature exists for: a retrieved chunk has to come back
    as a citation an operator can act on."""
    source = make_source(container, docs)
    run(container, source.id)

    citations: list[dict] = []
    context = container.knowledge.as_context("collect your laptop", k=3,
                                             scopes=["org"], citations=citations)
    assert context and citations
    assert any(c["title"].endswith("day-one.md") for c in citations)
    assert all(c["url"].startswith("file://") for c in citations if c["url"])


def test_resync_of_an_unchanged_folder_embeds_nothing(container, docs):
    source = make_source(container, docs)
    run(container, source.id)

    counter = CountingEmbedder(container.knowledge.embedder)
    container.knowledge.embedder = counter
    result = run(container, source.id)

    assert result["job"]["state"] == "completed"
    # Gate 1: unchanged mtime:size means the file is never even read, so the
    # embedder is never reached. Zero is the assertion — not "fewer".
    assert counter.texts == 0


def test_an_edited_file_is_re_embedded_and_others_are_not(container, docs):
    source = make_source(container, docs)
    run(container, source.id)

    (docs / "notes" / "meeting.txt").write_text(
        "Revised sprint planning notes: the Q3 launch slips to October.")
    counter = CountingEmbedder(container.knowledge.embedder)
    container.knowledge.embedder = counter
    run(container, source.id)

    assert counter.texts > 0, "the edited file must be re-embedded"
    assert counter.calls == 1, "only the edited file should reach the embedder"
    hits = container.knowledge.search_chunks("Q3 launch slips to October",
                                             scopes=["org"], k=3)
    assert hits


def test_a_touched_but_identical_file_does_not_reach_the_embedder(container, docs):
    """Gate 2. A backup tool or a `touch` moves mtime without changing bytes;
    paying the embedder for that is the cost this second gate removes."""
    source = make_source(container, docs)
    run(container, source.id)

    target = docs / "notes" / "meeting.txt"
    body = target.read_text()
    target.write_text(body)                      # same bytes, new mtime
    os.utime(target, (0, 0))                     # force the version to differ

    counter = CountingEmbedder(container.knowledge.embedder)
    container.knowledge.embedder = counter
    run(container, source.id)
    assert counter.texts == 0


def test_a_deleted_file_is_pruned_from_documents_and_vectors(container, docs):
    source = make_source(container, docs)
    run(container, source.id)
    assert container.knowledge.search_chunks("sprint planning", scopes=["org"], k=5)

    (docs / "notes" / "meeting.txt").unlink()
    result = run(container, source.id)
    assert result["job"]["state"] == "completed"

    # Asserted against the stores themselves, not the relational rows: a test
    # that only checked `sync_items` would pass with the whole file still
    # embedded and still being cited.
    assert container.syncs.counts(source.id)["items"] == 2
    remaining = container.knowledge.search_chunks("sprint planning notes for Q3",
                                                  scopes=["org"], k=10)
    assert not any("meeting" in h["title"] for h in remaining)


def test_prune_can_be_switched_off(container, docs):
    source = make_source(container, docs, prune_deleted=False)
    run(container, source.id)
    (docs / "notes" / "meeting.txt").unlink()
    run(container, source.id)
    assert container.syncs.counts(source.id)["items"] == 3


def test_a_cancelled_pass_prunes_nothing(container, docs):
    """The most destructive thing this package could do is treat a truncated
    pass as evidence of deletion. A cancel is exactly that case."""
    source = make_source(container, docs)
    run(container, source.id)
    before = container.syncs.counts(source.id)["items"]

    for path in (docs / "notes" / "meeting.txt", docs / "index.md"):
        path.unlink()

    runner = container.syncs._runner_for(source.id)
    real_observe = runner.jobs.observe

    def cancel_immediately(job_id, heartbeat=True):
        runner.jobs.request_cancel(job_id)
        return real_observe(job_id, heartbeat)

    runner.jobs.observe = cancel_immediately
    container.syncs.start(source.id, background=False)
    runner.jobs.observe = real_observe

    assert container.syncs.counts(source.id)["items"] == before, \
        "a cancelled pass must not delete anything"


def test_hitting_the_item_cap_suppresses_pruning(container, docs):
    """Same principle as a cancel: an enumeration that stopped early did not see
    the whole source, so "not seen" does not mean "deleted"."""
    source = make_source(container, docs)
    run(container, source.id)
    assert container.syncs.counts(source.id)["items"] == 3

    container.syncs.start(source.id, background=False, max_items=1)
    assert container.syncs.counts(source.id)["items"] == 3


def test_deleting_a_source_removes_its_vectors_and_documents(container, docs):
    source = make_source(container, docs)
    run(container, source.id)
    assert container.knowledge.search_chunks("company handbook", scopes=["org"], k=5)

    assert container.syncs.delete_source(source.id) is True
    assert container.knowledge.search_chunks("company handbook root page",
                                             scopes=["org"], k=5) == []
    assert container.db.query(
        "SELECT * FROM sync_items WHERE source_id=?", (source.id,)) == []


def test_registering_a_folder_outside_the_roots_fails_the_request(container, tmp_path):
    """Eager validation: the failure belongs on the call that registered the
    source, not on a background thread nobody is watching."""
    outside = Path("/etc")
    with pytest.raises(ValueError):
        container.syncs.create_source("etc", kind="local_folder", kb_scope="org",
                                      location=str(outside))
    # And no half-registered row is left behind.
    assert [s for s in container.crawls.list_sources() if s["kind"] == "local_folder"] == []


def test_a_missing_folder_fails_the_job_not_the_process(container, docs):
    source = make_source(container, docs)
    run(container, source.id)
    import shutil
    shutil.rmtree(docs)
    result = container.syncs.start(source.id, background=False)
    assert result["job"]["state"] == "failed"
    assert "not a directory" in (result["job"]["error"] or "")
