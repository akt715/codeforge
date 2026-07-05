from pathlib import Path

from codeforge.config import Settings


def test_env_prefix_overrides(monkeypatch):
    monkeypatch.setenv("CODEFORGE_GRAPH_BACKEND", "neo4j")
    monkeypatch.setenv("CODEFORGE_LLM_PROVIDER", "anthropic")
    s = Settings(_env_file=None)
    assert s.graph_backend == "neo4j"
    assert s.llm_provider == "anthropic"


def test_derived_paths(tmp_path: Path):
    s = Settings(_env_file=None, data_dir=tmp_path / "d")
    assert s.db_path == tmp_path / "d" / "codeforge.db"
    assert s.repos_dir == tmp_path / "d" / "repos"
    assert s.workspaces_dir == tmp_path / "d" / "workspaces"


def test_explicit_workspace_dir_wins(tmp_path: Path):
    s = Settings(_env_file=None, data_dir=tmp_path / "d", workspace_dir=tmp_path / "ws")
    assert s.workspaces_dir == tmp_path / "ws"


def test_ignored_dir_set_parses_and_strips():
    s = Settings(_env_file=None, ignored_dirs=" .git , node_modules ,, dist ")
    assert s.ignored_dir_set == {".git", "node_modules", "dist"}
