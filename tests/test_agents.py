"""Agents v2: per-agent LLM routing (profiles + per-node overrides), domain
guardrails (out_of_domain verdicts), availability toggles, and the test
agent — detect / run / generate against real workspaces, offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeforge.agents.specialists import ROLES, SpecialistAgent
from codeforge.agents.test_agent import TestAgent


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _wait_run(client, wait_until, run_id, statuses=("completed",), timeout=60):
    return wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())["status"]
        in statuses and r, timeout=timeout)


class FakeLLM:
    name = "fake"

    def __init__(self, reply: dict):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2):
        return json.dumps(self.reply)

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        self.calls.append((system, messages[-1]["content"]))
        return dict(self.reply)


# ---------------- profiles & routing --------------------------------------------

def test_agents_api_lists_roles_and_updates_profiles(client):
    agents = {a["role"]: a for a in client.get("/api/agents").json()}
    assert set(agents) == set(ROLES) | {"test"}
    assert agents["security"]["node_type"] == "agent.security"
    assert agents["test"]["profile"]["enabled"] is True

    updated = client.put("/api/agents/security", json={
        "provider": "mock", "model": "sec-model", "extra_focus": "PCI-DSS"})
    assert updated.status_code == 200
    profile = updated.json()
    assert (profile["provider"], profile["model"]) == ("mock", "sec-model")

    assert client.put("/api/agents/security",
                      json={"provider": "does-not-exist"}).status_code == 422
    assert client.put("/api/agents/nope", json={}).status_code == 404

    probe = client.post("/api/agents/security/test").json()
    assert probe["ok"] is True and probe["provider"] == "mock"


def test_profile_routes_role_to_its_own_provider(container):
    container.agent_profiles.set("database", model="db-model", provider="mock")
    routed = container.specialists.provider_for("database")
    assert routed is not container.llm
    assert routed.model == "db-model"
    # same config resolves to the same cached instance
    assert container.specialists.provider_for("database") is routed
    # node-level override beats the profile
    node_routed = container.specialists.provider_for(
        "database", {"model": "node-model"})
    assert node_routed.model == "node-model"
    # roles without a profile stay on the platform default
    assert container.specialists.provider_for("architect") is container.llm


def test_disabled_agent_refuses_to_run(container):
    container.agent_profiles.set("cloud", enabled=False)
    with pytest.raises(RuntimeError, match="disabled"):
        container.specialists.run("cloud", "assess something")


# ---------------- domain guardrails ----------------------------------------------

def test_out_of_domain_verdict_is_normalized():
    llm = FakeLLM({"summary": "This is a marketing plan, not database work.",
                   "verdict": "out_of_domain",
                   "findings": [{"severity": "low", "issue": "x",
                                 "recommendation": "y"}],
                   "risks": ["should be empty"]})
    report = SpecialistAgent(llm).run("database", "Review our Q3 ad campaign")
    assert report["verdict"] == "out_of_domain"
    assert report["result"] == "out_of_domain"     # drives flow edge labels
    assert report["findings"] == [] and report["risks"] == []


def test_system_prompt_carries_domain_lock_and_extra_focus(container):
    llm = FakeLLM({"summary": "ok", "verdict": "approve", "findings": [],
                   "risks": []})
    container.agent_profiles.set("security", extra_focus="PCI-DSS scope")
    agent = SpecialistAgent(llm, profiles=container.agent_profiles)
    report = agent.run("security", "review the auth change")
    system, _ = llm.calls[0]
    assert "out_of_domain" in system and "ONLY within that specialty" in system
    assert "PCI-DSS scope" in system
    assert report["result"] == "approve"


def test_unknown_verdict_downgrades_to_concerns():
    llm = FakeLLM({"summary": "??", "verdict": "lgtm!!", "findings": [], "risks": []})
    assert SpecialistAgent(llm).run("architect", "x")["verdict"] == "concerns"


# ---------------- test agent: detection ------------------------------------------

@pytest.mark.parametrize("layout,expected", [
    ({"pytest.ini": "[pytest]\n"}, "pytest"),
    ({"pyproject.toml": "[tool.pytest.ini_options]\n"}, "pytest"),
    ({"tests/test_a.py": "def test(): pass\n"}, "pytest"),
    ({"package.json": '{"scripts": {"test": "jest"}}'}, "npm"),
    ({"go.mod": "module x\n"}, "go"),
    ({"Cargo.toml": "[package]\n"}, "cargo"),
    ({"Makefile": "test:\n\techo ok\n"}, "make"),
])
def test_detect_frameworks(tmp_path, layout, expected):
    for name, content in layout.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    assert TestAgent.detect(tmp_path)["framework"] == expected


def test_detect_nothing(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n")
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}')
    assert TestAgent.detect(tmp_path) is None


# ---------------- test agent: execution ------------------------------------------

def test_run_mode_executes_existing_tests(client, container, sample_repo):
    (sample_repo / "tests").mkdir()
    (sample_repo / "tests" / "test_math.py").write_text(
        "from pkg.math_utils import add\n\n\ndef test_add():\n"
        "    assert add(2, 3) == 5\n")
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]

    out = container.test_agent.run(repo_id, mode="run")
    assert out["framework"] == "pytest" and out["passed"] is True
    assert out["result"] == "success" and "1 passed" in out["output"]


def test_run_mode_reports_failures(client, container, sample_repo):
    (sample_repo / "tests").mkdir()
    (sample_repo / "tests" / "test_math.py").write_text(
        "from pkg.math_utils import add\n\n\ndef test_add():\n"
        "    assert add(2, 3) == 6\n")
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]

    out = container.test_agent.run(repo_id, mode="run")
    assert out["passed"] is False and out["result"] == "failure"
    assert "1 failed" in out["output"]


def test_run_mode_without_tests_reports_no_tests(client, container, sample_repo):
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]
    out = container.test_agent.run(repo_id, mode="run")
    assert out["result"] == "no_tests" and out["passed"] is False


def test_auto_mode_generates_and_runs_when_repo_has_no_tests(
        client, container, sample_repo):
    """The exit path the user asked for: no tests in the repo → the agent
    writes some (mock LLM) and actually executes them."""
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]

    out = container.test_agent.run(repo_id, mode="auto", target="add()")
    assert out["generated_files"], "expected generated test files"
    assert out["generated_files"][0]["path"].startswith("tests/")
    assert out["passed"] is True and out["result"] == "success"
    # the workspace is disposable and cleaned up — the repo itself untouched
    assert not (sample_repo / "tests" / "test_codeforge_generated.py").exists()


def test_agent_test_node_in_a_flow_with_result_branching(
        client, container, wait_until, sample_repo):
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]
    flow = client.post("/api/flows", json={
        "name": "test gate", "nodes": [
            _n("s", "start"),
            _n("qa", "agent.test", repo_id="{{start.repo_id}}", mode="auto",
               target="math utils"),
            _n("ok", "transform", template="suite green"),
            _n("ko", "transform", template="suite red"),
            _n("e", "end", output="{{ok.text}}{{ko.text}}")],
        "edges": [_e("s", "qa"), _e("qa", "ok", when="success"),
                  _e("qa", "ko", when="failure"), _e("ok", "e"), _e("ko", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"repo_id": repo_id}}).json()
    done = _wait_run(client, wait_until, run["id"], timeout=120)
    assert done["status"] == "completed", done.get("error")
    assert done["node_states"]["ok"]["status"] == "done"
    assert done["node_states"]["ko"]["status"] == "skipped"
    assert done["context"]["e"]["output"] == "suite green"


def test_disabled_test_agent_blocks_the_node(client, container, wait_until,
                                             sample_repo):
    container.agent_profiles.set("test", enabled=False)
    repo_id = client.post("/api/repos", json={
        "local_path": str(sample_repo), "name": "sample"}).json()["id"]
    flow = client.post("/api/flows", json={
        "name": "blocked", "nodes": [
            _n("s", "start"), _n("qa", "agent.test", repo_id=repo_id),
            _n("e", "end")],
        "edges": [_e("s", "qa"), _e("qa", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"], statuses=("failed",))
    assert "disabled" in done["error"]


# ---------------- specialist investigation tools ---------------------------

class ScriptedLLM:
    """Replies from a fixed script; records every (system, messages) call."""
    name = "scripted"
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2):
        self.calls.append({"system": system, "messages": messages})
        return self.replies.pop(0)

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        import json
        return json.loads(self.complete(system, messages, max_tokens))


def test_specialist_tools_grants_match_the_role():
    from codeforge.agents.specialists import ROLE_TOOLS, ROLES
    assert set(ROLE_TOOLS) == set(ROLES)          # every role has a grant list
    assert "neighbors" in ROLE_TOOLS["architect"]      # structure analysis
    assert "neighbors" in ROLE_TOOLS["reviewer"]
    assert "neighbors" not in ROLE_TOOLS["release"]    # not their job
    assert "kb_search" in ROLE_TOOLS["docs"]           # org docs matter here
    for role, tools in ROLE_TOOLS.items():
        assert {"search_code", "read_file"} <= set(tools), role


def test_specialist_investigates_with_tools_before_reporting(container, indexed_repo):
    llm = ScriptedLLM([
        '{"tool": "search_code", "args": {"query": "add function"}}',
        '{"summary": "Looked at the code.", "verdict": "approve",'
        ' "findings": [], "risks": []}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "review the math utils",
                                       repo_id=indexed_repo)
    assert report["verdict"] == "approve"
    assert report["tools_used"] == ["search_code"]
    # the tool section advertised only the reviewer's grants, and the second
    # turn carried the tool result back to the model
    assert "search_code" in llm.calls[0]["system"]
    assert "TOOL RESULT" in llm.calls[1]["messages"][-1]["content"]


def test_specialist_read_file_tool_returns_source(container, indexed_repo):
    """read_file must return the actual file lines, not error. Regression for
    the `_roots` values being plain strings — the tool called str.resolve()
    and every read_file call errored, so specialists could never confirm a
    finding by reading code (they only ever saw search_code snippets)."""
    # exercise the tool directly: it should return numbered source, no error
    out = container.specialists._run_tool(
        indexed_repo, {"tool": "read_file",
                       "args": {"path": "pkg/math_utils.py", "start": 1, "end": 20}})
    assert "error" not in out.lower(), out
    assert "def add" in out                    # real content came back
    assert out.lstrip().startswith("1:")       # numbered from the requested start

    # and it stays inside the repo — traversal is refused
    escaped = container.specialists._run_tool(
        indexed_repo, {"tool": "read_file", "args": {"path": "../../../etc/passwd"}})
    assert "escapes the repository" in escaped


def test_specialist_reads_file_through_the_tool_loop(container, indexed_repo):
    """Full loop: the model asks to read a file, gets the source back, then
    reports. Catches wiring regressions between run() and _run_tool()."""
    llm = ScriptedLLM([
        '{"tool": "read_file", "args": {"path": "pkg/math_utils.py", "start": 1, "end": 20}}',
        '{"summary": "Read the source and it is fine.", "verdict": "approve",'
        ' "findings": [], "risks": []}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "review the math utils",
                                       repo_id=indexed_repo)
    assert report["verdict"] == "approve"
    assert report["tools_used"] == ["read_file"]
    # the source the tool returned was carried back to the model, not an error
    tool_result = llm.calls[1]["messages"][-1]["content"]
    assert "def add" in tool_result
    assert "'str' object" not in tool_result


def test_specialist_turn_budget_node_beats_profile_beats_default(container, indexed_repo):
    """The investigation-turn budget resolves node config > agent profile >
    platform default, and the prompt advertises the budget that is enforced."""
    from codeforge.agents.specialists import DEFAULT_MAX_STEPS
    final = ('{"summary": "ok", "verdict": "approve", "findings": [],'
             ' "risks": []}')

    llm = ScriptedLLM([final])
    container.specialists.llm = llm
    container.specialists.run("reviewer", "s", repo_id=indexed_repo)
    assert f"at most {DEFAULT_MAX_STEPS} tool calls" in llm.calls[0]["system"]

    container.agent_profiles.set("reviewer", max_steps=12)
    llm = ScriptedLLM([final])
    container.specialists.llm = llm
    container.specialists.run("reviewer", "s", repo_id=indexed_repo)
    assert "at most 12 tool calls" in llm.calls[0]["system"]

    llm = ScriptedLLM([final])
    container.specialists.llm = llm
    container.specialists.run("reviewer", "s", repo_id=indexed_repo, max_steps=3)
    assert "at most 3 tool calls" in llm.calls[0]["system"]

    # absurd values clamp to the cap instead of running away
    llm = ScriptedLLM([final])
    container.specialists.llm = llm
    container.specialists.run("reviewer", "s", repo_id=indexed_repo, max_steps=999)
    assert "at most 32 tool calls" in llm.calls[0]["system"]


def test_specialist_turn_budget_exhaustion_still_yields_a_report(container, indexed_repo):
    """A model that keeps calling tools past the budget gets the final-report
    demand — the run ends with a report, never a dangling tool call."""
    container.agent_profiles.set("reviewer", max_steps=1)
    llm = ScriptedLLM([
        '{"tool": "search_code", "args": {"query": "a"}}',
        '{"tool": "search_code", "args": {"query": "b"}}',
        '{"summary": "forced", "verdict": "approve", "findings": [], "risks": []}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "s", repo_id=indexed_repo)
    assert report["summary"] == "forced"
    assert "at most 1 tool calls" in llm.calls[0]["system"]


def test_agents_api_max_steps_roundtrip_and_bounds(client):
    updated = client.put("/api/agents/reviewer", json={"max_steps": 12})
    assert updated.status_code == 200
    assert updated.json()["max_steps"] == 12
    assert client.put("/api/agents/reviewer",
                      json={"max_steps": 99}).status_code == 422


def test_specialist_node_offers_investigation_turns_field():
    from codeforge.flows.nodes import describe_node_types
    types = {t["type"]: t for t in describe_node_types()}
    fields = {f["name"]: f for f in types["agent.architect"]["fields"]}
    assert fields["max_steps"]["advanced"]
    assert "turns" in fields["max_steps"]["label"].lower()


def test_specialist_without_repo_gets_no_code_tools(container):
    llm = ScriptedLLM([
        '{"summary": "No repo attached.", "verdict": "concerns",'
        ' "findings": [], "risks": []}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "review something")
    assert report["tools_used"] == []
    # reviewer has no kb_search grant, so with no repo there is no tool
    # section at all — single-shot JSON path
    assert "INVESTIGATE BEFORE JUDGING" not in llm.calls[0]["system"]


def test_agents_api_lists_tools_per_role(client):
    agents = {a["role"]: a for a in client.get("/api/agents").json()}
    assert "neighbors" in agents["architect"]["tools"]
    assert "kb_search" in agents["docs"]["tools"]
    assert agents["test"]["tools"] == ["detect_test_suite", "run_tests",
                                       "generate_tests"]


# ---------------- role guides + evidence contract ---------------------------

def test_every_role_has_a_guide_and_it_reaches_the_prompt():
    from codeforge.agents.specialists import ROLE_GUIDES, ROLES, SPECIALIST_SYSTEM
    assert set(ROLE_GUIDES) == set(ROLES)
    for role, guide in ROLE_GUIDES.items():
        # every guide is an ordered method checklist (rag words its own lead-in)
        assert guide.startswith("Method — "), role
    system = SPECIALIST_SYSTEM.format(title="Security Engineer",
                                      focus="x", guide=ROLE_GUIDES["security"])
    assert "TASK:specialist" in system            # mock-provider switch marker
    assert "Severity rubric" in system
    assert "trust boundaries" in system.lower()   # the role guide made it in
    assert '"confidence"' in system and '"location"' in system


def test_findings_are_sanitized_to_the_contract(container):
    llm = ScriptedLLM([
        '{"summary": "ok", "verdict": "concerns", "findings": ['
        '  {"severity": "CRITICAL!!", "issue": "bad thing"},'
        '  "a bare string finding",'
        '  {"severity": "low", "issue": "fine", "location": "a.py:1",'
        '   "recommendation": "fix", "confidence": "high"}'
        '], "risks": []}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "review something")
    f0, f1, f2 = report["findings"]
    assert f0["severity"] == "medium"             # unknown vocab clamped
    assert f0["confidence"] == "medium"
    assert f1["issue"] == "a bare string finding"  # malformed kept, not dropped
    assert f2 == {"severity": "low", "issue": "fine", "location": "a.py:1",
                  "recommendation": "fix", "confidence": "high"}


# --- finding excerpts --------------------------------------------------------
# Findings located at `path:line` get the cited source (± 1 line) attached, so
# a report reader can verify the finding without opening the tool.

def test_attach_excerpts_resolves_locations_inside_the_repo(tmp_path):
    from codeforge.agents.specialists import _attach_excerpts
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\n")
    findings = [
        {"issue": "ok", "location": "pkg/m.py:2"},
        {"issue": "range", "location": "pkg/m.py:3-4"},
        {"issue": "prose", "location": "somewhere in m.py"},
        {"issue": "escape", "location": "../secrets.txt:1"},
        {"issue": "out of range", "location": "pkg/m.py:99"},
        {"issue": "missing file", "location": "pkg/nope.py:1"},
    ]
    _attach_excerpts(findings, str(tmp_path))
    assert findings[0]["excerpt"] == "1: a = 1\n2: b = 2\n3: c = 3"
    assert findings[1]["excerpt"].splitlines()[0] == "2: b = 2"
    for f in findings[2:]:                 # unresolvable → no excerpt, no error
        assert "excerpt" not in f


def test_specialist_findings_carry_code_excerpts(container, indexed_repo):
    llm = ScriptedLLM([
        '{"summary": "Found it.", "verdict": "concerns", "risks": [],'
        ' "findings": [{"severity": "medium", "issue": "add is untyped",'
        ' "location": "pkg/math_utils.py:4", "recommendation": "annotate",'
        ' "confidence": "high"}]}',
    ])
    container.specialists.llm = llm
    report = container.specialists.run("reviewer", "review the math utils",
                                       repo_id=indexed_repo)
    assert "def add(a, b):" in report["findings"][0]["excerpt"]
    # the markdown assessment leads with the verdict and carries the excerpt
    assert report["assessment"].startswith("**Verdict: CONCERNS**")
    assert "def add(a, b):" in report["assessment"]
