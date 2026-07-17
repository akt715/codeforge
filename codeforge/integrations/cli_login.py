"""In-product OAuth 2.0 sign-in for the agent-CLI connectors (Claude Code /
Codex / GitHub Copilot).

The vendors do not let third-party apps run their OAuth token exchange —
the OAuth client ids belong to their own CLIs, which also own credential
storage (OS keychain, ~/.codex/auth.json, gh's config). So CodeForge drives
the official flow instead of re-implementing it: spawn the CLI's login
command under a PTY, scrape the OAuth authorization URL / device code it
prints, surface both in the UI, feed a pasted authorization code back to the
CLI when its flow asks for one, and treat exit 0 as signed in. The browser
leg — authorization-code + PKCE for Claude and Codex, the device-
authorization grant for GitHub — is the vendor's own flow, untouched, so
nothing here breaks when they rotate secrets or add checks.

Claude extra: `claude setup-token` mints a long-lived OAuth token intended
for exactly this headless hand-off. When one appears in the output it is
passed to `on_claude_token` (the container persists it and injects it as
CLAUDE_CODE_OAUTH_TOKEN into every claude_local turn), then redacted from
the transcript the UI sees. Sign in once in the product; every agent turn
after that is authenticated even if `claude login` never ran on this box.

Windows note: this module needs a POSIX PTY (the login TUIs refuse plain
pipes); on Windows `start()` raises with a "run the CLI login manually"
message instead.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

_TIMEOUT_S = 600          # a human finishing a browser flow, not an API call
_FALLBACK_WINDOW_S = 8    # candidate died this fast → try the next command
_TRANSCRIPT_LIMIT = 4000

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_URL = re.compile(r"https://[^\s\x1b<>\"'()\[\]]+")
_AUTH_HINTS = ("oauth", "authorize", "login", "device", "activate", "auth")
_USER_CODE = re.compile(r"\b[A-Z0-9]{4,8}-[A-Z0-9]{4,8}\b")
_PASTE_PROMPT = re.compile(r"(?i)paste[^\n]*code|enter[^\n]*code|authorization code")
_CLAUDE_TOKEN = re.compile(r"sk-ant-oat[0-9A-Za-z_\-]+")


def _resolve(argv: tuple[str, ...]) -> list[str] | None:
    """Swap the command name for a concrete binary path, or None if absent.
    claude/codex use the same discovery as the providers (PATH + VS Code
    extension bundles); everything else is a plain PATH lookup."""
    from codeforge.integrations.local_agents import find_claude_binary, find_codex_binary
    finders = {"claude": find_claude_binary, "codex": find_codex_binary}
    binary = finders.get(argv[0], lambda: shutil.which(argv[0]))()
    return [binary, *argv[1:]] if binary else None


# Candidate login commands per connector, tried in order: first whose binary
# exists is spawned; if it dies within _FALLBACK_WINDOW_S the next one runs.
# copilot: the standalone Copilot CLI when present, else `gh auth login`
# (GitHub's documented device-authorization flow) which Copilot tooling reads.
LOGIN_SPECS: dict[str, tuple[tuple[str, ...], ...]] = {
    "claude_code": (("claude", "setup-token"),),
    "codex": (("codex", "login"),),
    "copilot": (("copilot", "login"),
                ("gh", "auth", "login", "--web", "--hostname", "github.com")),
}

_INSTALL_HINTS = {
    "claude_code": "install the Claude Code CLI (npm i -g @anthropic-ai/claude-code)",
    "codex": "install the Codex CLI (npm i -g @openai/codex) or the OpenAI VS Code extension",
    "copilot": "install the Copilot CLI (npm i -g @github/copilot) or the GitHub CLI (gh)",
}


class _Session:
    def __init__(self, connector_id: str, candidates: list[list[str]],
                 on_claude_token=None, on_complete=None):
        self.connector_id = connector_id
        self.status = "waiting"       # waiting | completed | failed | cancelled
        self.error = ""
        self.auth_url = ""
        self.user_code = ""
        self.needs_code = False
        self.command = ""
        self.started_at = time.time()
        self._transcript = ""
        self._candidates = candidates
        self._on_claude_token = on_claude_token
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._master_fd: int | None = None
        self._cwd = tempfile.mkdtemp(prefix="codeforge-login-")
        self._spawn(candidates.pop(0))

    def _spawn(self, argv: list[str]) -> None:
        import pty  # POSIX-only; guarded by CliLoginManager.start
        self.command = " ".join(os.path.basename(argv[0]).split() + argv[1:])
        self._spawned_at = time.time()
        master, slave = pty.openpty()
        env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
        self._proc = subprocess.Popen(
            argv, stdin=slave, stdout=slave, stderr=slave, env=env,
            cwd=self._cwd, start_new_session=True)
        os.close(slave)
        self._master_fd = master
        threading.Thread(target=self._pump, args=(master, self._proc),
                         daemon=True).start()
        threading.Thread(target=self._wait, args=(self._proc,),
                         daemon=True).start()

    def _pump(self, fd: int, proc: subprocess.Popen) -> None:
        while True:
            try:
                chunk = os.read(fd, 2048)
            except OSError:
                break
            if not chunk:
                break
            with self._lock:
                if proc is not self._proc:
                    break
                self._transcript = (self._transcript
                                    + chunk.decode(errors="replace"))[-_TRANSCRIPT_LIMIT * 2:]
                self._parse()

    def _parse(self) -> None:
        text = _ANSI.sub("", self._transcript)
        token = _CLAUDE_TOKEN.search(text)
        if token and self._on_claude_token:
            cb, self._on_claude_token = self._on_claude_token, None
            try:
                cb(token.group(0))
            except Exception:  # noqa: BLE001 — persisting must never kill the pump
                pass
        urls = _URL.findall(text)
        if not self.auth_url:
            authish = [u for u in urls if any(h in u.lower() for h in _AUTH_HINTS)]
            if authish or urls:
                self.auth_url = (authish or urls)[0].rstrip(".,;:")
        if not self.user_code:
            without_urls = _URL.sub(" ", text)
            m = _USER_CODE.search(without_urls)
            if m:
                self.user_code = m.group(0)
        if _PASTE_PROMPT.search(text):
            self.needs_code = True

    def _wait(self, proc: subprocess.Popen) -> None:
        try:
            code = proc.wait(timeout=_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            with self._lock:
                if proc is self._proc and self.status == "waiting":
                    self.status, self.error = "failed", f"timed out after {_TIMEOUT_S}s"
            return
        completed = False
        with self._lock:
            if proc is not self._proc or self.status != "waiting":
                return
            if code == 0:
                self.status = "completed"
                completed = True
            elif (self._candidates
                  and time.time() - self._spawned_at < _FALLBACK_WINDOW_S):
                # the preferred command isn't available in this install —
                # fall through to the next one without failing the session
                self._transcript += "\r\n--- trying fallback login command ---\r\n"
                self._close_fd()
                self._spawn(self._candidates.pop(0))
            else:
                self.status = "failed"
                self.error = f"`{self.command}` exited with code {code}"
        if completed and self._on_complete:
            try:
                self._on_complete(self.connector_id)
            except Exception:  # noqa: BLE001 — must never kill the wait thread
                pass

    def submit_code(self, code: str) -> None:
        with self._lock:
            if self.status != "waiting" or self._master_fd is None:
                raise RuntimeError("no login waiting for a code")
            os.write(self._master_fd, (code.strip() + "\r").encode())
            self.needs_code = False

    def cancel(self) -> None:
        with self._lock:
            if self.status == "waiting":
                self.status = "cancelled"
            proc = self._proc
            if proc and proc.poll() is None:
                proc.kill()
            self._close_fd()

    def _close_fd(self) -> None:
        if self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None

    def snapshot(self) -> dict:
        with self._lock:
            transcript = _ANSI.sub("", self._transcript)[-_TRANSCRIPT_LIMIT:]
            transcript = _CLAUDE_TOKEN.sub("sk-ant-oat…[captured]", transcript)
            return {
                "active": True, "connector": self.connector_id,
                "status": self.status, "command": self.command,
                "auth_url": self.auth_url, "user_code": self.user_code,
                "needs_code": self.needs_code, "error": self.error,
                "transcript": transcript,
                "started_at": self.started_at,
            }


class CliLoginManager:
    """One in-flight login session per connector, driven over the REST API."""

    def __init__(self, on_claude_token=None, on_complete=None):
        self._on_claude_token = on_claude_token
        self._on_complete = on_complete
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def start(self, connector_id: str) -> dict:
        if connector_id not in LOGIN_SPECS:
            raise KeyError(connector_id)
        if os.name != "posix":
            raise RuntimeError("in-product CLI sign-in needs a POSIX terminal; "
                               "run the CLI's login command manually instead")
        candidates = [c for c in (_resolve(a) for a in LOGIN_SPECS[connector_id]) if c]
        if not candidates:
            raise RuntimeError("no login CLI found — "
                               + _INSTALL_HINTS.get(connector_id, "install the CLI"))
        with self._lock:
            existing = self._sessions.get(connector_id)
            if existing:
                existing.cancel()
            on_token = (self._on_claude_token
                        if connector_id == "claude_code" else None)
            self._sessions[connector_id] = _Session(
                connector_id, candidates, on_claude_token=on_token,
                on_complete=self._on_complete)
            return self._sessions[connector_id].snapshot()

    def status(self, connector_id: str) -> dict:
        with self._lock:
            session = self._sessions.get(connector_id)
        return session.snapshot() if session else {"active": False,
                                                   "connector": connector_id}

    def submit_code(self, connector_id: str, code: str) -> dict:
        with self._lock:
            session = self._sessions.get(connector_id)
        if not session:
            raise RuntimeError("no login session in progress")
        session.submit_code(code)
        return session.snapshot()

    def cancel(self, connector_id: str) -> dict:
        with self._lock:
            session = self._sessions.pop(connector_id, None)
        if session:
            session.cancel()
            return session.snapshot()
        return {"active": False, "connector": connector_id}
