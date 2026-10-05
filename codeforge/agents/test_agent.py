"""Test agent: detects how a repository is tested, runs its suite, and —
when a repo has no tests (or more are wanted) — writes test cases with the
LLM and executes them.

Everything runs in an isolated workspace (the same ExecutionEngine the coding
workflow uses), never in the indexed clone. The structured output feeds flow
edges: `result` is success / failure / no_tests.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path

log = logging.getLogger("codeforge.testagent")

TESTGEN_SYSTEM = """TASK:testgen
You are a senior test engineer. Write focused, deterministic test cases for
the subject using the repository context. Match the repo's language and test
framework ({framework}). Tests must be runnable as-is: import from the real
module paths shown in the context, no placeholders, no network access.
Reply with ONLY JSON:
{{"files": [{{"path": "{example_path}", "content": "<full file>"}}],
  "notes": "<1-2 sentences on coverage>"}}"""

# Where generated tests go, per framework — the build tool only runs tests it
# finds under its own test source root.
_EXAMPLE_TEST_PATH = {
    "maven": "src/test/java/<package/path>/<Subject>Test.java",
    "gradle": "src/test/java/<package/path>/<Subject>Test.java",
    "npm": "<dir>/<name>.test.ts",
    "go": "<package dir>/<name>_test.go",
    "cargo": "tests/<name>.rs",
}

# framework -> (marker predicate, run command)
_PYTEST_NO_TESTS_EXIT = 5


class TestAgent:
    __test__ = False        # not a pytest test class, despite the name

    def __init__(self, get_llm, retriever, executor, get_repo):
        self.get_llm = get_llm        # (overrides|None) -> LLMProvider
        self.retriever = retriever
        self.executor = executor
        self.get_repo = get_repo

    # ---------------- detection ------------------------------------------
    @staticmethod
    def detect(root: Path) -> dict | None:
        """Best-effort test-setup detection, most specific first.
        Returns {framework, command} or None."""
        root = Path(root)

        def read(name: str) -> str:
            p = root / name
            try:
                return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            except OSError:
                return ""

        if (root / "pytest.ini").exists() or "[tool.pytest" in read("pyproject.toml") \
                or "[tool:pytest]" in read("setup.cfg"):
            return {"framework": "pytest", "command": "python -m pytest -q"}
        has_py_tests = any(root.glob("tests/test_*.py")) or any(root.glob("test_*.py")) \
            or any(root.glob("*/tests/test_*.py")) or any(root.glob("tests/*_test.py"))
        if has_py_tests:
            return {"framework": "pytest", "command": "python -m pytest -q"}
        pkg = read("package.json")
        if pkg:
            try:
                script = json.loads(pkg).get("scripts", {}).get("test", "")
            except json.JSONDecodeError:
                script = ""
            if script and "no test specified" not in script:
                return {"framework": "npm", "command": "npm test --silent"}
        if (root / "go.mod").exists():
            return {"framework": "go", "command": "go test ./..."}
        if (root / "Cargo.toml").exists():
            return {"framework": "cargo", "command": "cargo test --quiet"}
        # JVM: the project's own wrapper pins the build-tool version it was
        # written for, so it wins over whatever happens to be on PATH.
        if (root / "pom.xml").exists():
            mvn = "./mvnw" if (root / "mvnw").exists() else "mvn"
            return {"framework": "maven", "command": f"{mvn} -B -q test"}
        if (root / "build.gradle").exists() or (root / "build.gradle.kts").exists():
            gradle = "./gradlew" if (root / "gradlew").exists() else "gradle"
            return {"framework": "gradle", "command": f"{gradle} test --console=plain -q"}
        makefile = read("Makefile")
        if re.search(r"^test\s*:", makefile, re.M):
            return {"framework": "make", "command": "make test"}
        return None

    # ---------------- execution ------------------------------------------
    def run(self, repo_id: str, mode: str = "auto", target: str = "",
            command: str = "", timeout_s: int = 600,
            llm_overrides: dict | None = None) -> dict:
        """mode: auto (run detected tests, else generate) | run (existing
        tests only) | generate (write new tests and run them)."""
        if mode not in ("auto", "run", "generate"):
            raise ValueError(f"unknown test agent mode {mode!r}")
        repo = self.get_repo(repo_id)
        root = Path(repo["local_path"])
        detected = ({"framework": "custom", "command": command} if command
                    else self.detect(root))

        ws_id = f"testagent-{uuid.uuid4().hex[:8]}"
        self.executor.prepare(ws_id, str(root), f"tests/{ws_id}")
        try:
            if mode == "run" or (mode == "auto" and detected):
                if not detected:
                    return {"framework": "", "command": "", "exit_code": 0,
                            "passed": False, "output": "no test setup detected",
                            "generated_files": [], "result": "no_tests"}
                return self._execute(ws_id, detected, timeout_s, generated=[])
            generated = self._generate(repo_id, target, detected, llm_overrides)
            for f in generated:
                self.executor.write_file(ws_id, f["path"], f["content"])
            run_spec = detected or {"framework": "pytest",
                                    "command": "python -m pytest -q "
                                    + " ".join(f["path"] for f in generated)}
            return self._execute(ws_id, run_spec, timeout_s, generated=generated)
        finally:
            self.executor.cleanup(ws_id)

    def _execute(self, ws_id: str, spec: dict, timeout_s: int,
                 generated: list[dict]) -> dict:
        res = self.executor.run_command(ws_id, spec["command"],
                                        timeout=int(timeout_s))
        exit_code = res["exit_code"]
        no_tests = (spec["framework"] == "pytest"
                    and exit_code == _PYTEST_NO_TESTS_EXIT)
        result = ("success" if exit_code == 0
                  else "no_tests" if no_tests else "failure")
        return {"framework": spec["framework"], "command": spec["command"],
                "exit_code": exit_code, "passed": exit_code == 0,
                "output": (res["stdout"] + ("\n" + res["stderr"]
                                            if res["stderr"] else ""))[-6000:],
                "duration_s": res.get("duration_s", 0),
                "generated_files": generated, "result": result}

    def _generate(self, repo_id: str, target: str, detected: dict | None,
                  llm_overrides: dict | None) -> list[dict]:
        query = target or "core public functions and their behavior"
        try:
            rctx = self.retriever.retrieve(repo_id, query, k=6)
            context = rctx.as_prompt(max_chars=9000)
        except Exception as exc:  # noqa: BLE001 — unindexed repo still gets tests
            log.warning("test generation without retrieval context: %s", exc)
            context = ""
        framework = (detected or {}).get("framework", "pytest")
        llm = self.get_llm(llm_overrides)
        reply = llm.complete_json(
            TESTGEN_SYSTEM.format(framework=framework, example_path=_EXAMPLE_TEST_PATH.get(
                framework, "tests/test_<name>.py")),
            [{"role": "user", "content":
              f"SUBJECT:\n{query}\n\nREPO CONTEXT:\n{context}"}],
            max_tokens=4000)
        files = reply.get("files", []) if isinstance(reply, dict) else []
        files = [{"path": str(f["path"]), "content": str(f["content"])}
                 for f in files if isinstance(f, dict)
                 and f.get("path") and f.get("content")
                 and ".." not in str(f["path"]) and not str(f["path"]).startswith("/")]
        if not files:
            raise RuntimeError("test agent: the model returned no test files")
        return files
