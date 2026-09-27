"""CodeForge launcher: install with pip, run `codeforge`, get a browser.

    codeforge                  start the server and open the UI
    codeforge --demo           same, seeding the guided-demo workspace first
    codeforge stop             stop a background `codeforge start &`
    codeforge status           is it running? where?
    codeforge seed-demo        seed the demo workspace into the data dir
    codeforge --version

The server runs in the foreground (ctrl-C for a clean shutdown) — put it in
the background with your shell or a service manager. A pidfile in the data
directory makes `stop`/`status` work either way.
"""

from __future__ import annotations

import argparse
import inspect
import os
import signal
import sys
import threading
import time
import urllib.request

from codeforge import __version__


def _pidfile(data_dir: str) -> str:
    return os.path.join(data_dir, "codeforge.pid")


def _read_pid(data_dir: str) -> int | None:
    try:
        pid = int(open(_pidfile(data_dir)).read().strip())
        os.kill(pid, 0)   # raises if the process is gone
        return pid
    except (OSError, ValueError):
        return None


def _open_browser_when_up(url: str) -> None:
    """Poll the health of the server from a side thread; open the UI once
    it answers (so the browser never lands on a connection error)."""
    def poll():
        import webbrowser
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{url}/api/settings", timeout=1):
                    webbrowser.open(url)
                    return
            except Exception:  # noqa: BLE001 — still booting
                time.sleep(0.5)
    threading.Thread(target=poll, daemon=True).start()


def cmd_start(args) -> int:
    # CLI flags override env, env overrides persisted overrides/defaults —
    # set env before the Settings object is built.
    if args.port:
        os.environ["CODEFORGE_API_PORT"] = str(args.port)
    if args.host:
        os.environ["CODEFORGE_API_HOST"] = args.host
    if args.data_dir:
        os.environ["CODEFORGE_DATA_DIR"] = args.data_dir
    if args.provider:
        os.environ["CODEFORGE_LLM_PROVIDER"] = args.provider

    from codeforge.container import Container
    container = Container()
    s = container.settings
    url = f"http://{s.api_host}:{s.api_port}"

    if _read_pid(s.data_dir):
        print(f"CodeForge is already running (see `codeforge status`) — {url}")
        return 1

    if args.demo:
        from codeforge.demo import seed_demo
        result = seed_demo(container)
        print("demo workspace:", "seeded" if result["seeded"]
              else result["reason"])

    os.makedirs(s.data_dir, exist_ok=True)
    with open(_pidfile(s.data_dir), "w") as f:
        f.write(str(os.getpid()))

    if not args.no_browser:
        _open_browser_when_up(url)

    print(f"CodeForge v{__version__}  →  {url}   (ctrl-C to stop)")
    import uvicorn

    from codeforge.api.app import create_app
    try:
        uvicorn.run(create_app(container), host=s.api_host, port=s.api_port,
                    log_level="info")
    finally:
        try:
            os.remove(_pidfile(s.data_dir))
        except OSError:
            pass
    return 0


def _settings_data_dir(args) -> str:
    if args.data_dir:
        return args.data_dir
    from codeforge.config import Settings
    return Settings().data_dir


def cmd_stop(args) -> int:
    data_dir = _settings_data_dir(args)
    pid = _read_pid(data_dir)
    if not pid:
        print("CodeForge is not running.")
        return 1
    os.kill(pid, signal.SIGINT)   # uvicorn's clean-shutdown signal
    for _ in range(40):
        if _read_pid(data_dir) is None:
            print("stopped.")
            return 0
        time.sleep(0.25)
    print(f"still shutting down (pid {pid}) — check again with `codeforge status`")
    return 1


def cmd_status(args) -> int:
    data_dir = _settings_data_dir(args)
    pid = _read_pid(data_dir)
    running = pid is not None
    print(f"running (pid {pid}, data dir {data_dir})" if running else "not running")
    from codeforge.integrations.local_agents import describe_local_agents
    for name, info in describe_local_agents().items():
        detail = info["path"] if info["installed"] else \
            f"not found — install the CLI and run `{name} login`"
        print(f"agent CLI {name}: {detail}")
    return 0 if running else 1


def cmd_bridge(args) -> int:
    """Run the bundled local bridge (claude_service.js): lets the bridge /
    codex providers use a signed-in Claude Code or Codex CLI — standalone
    installs on PATH work; VS Code is NOT required."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        print("The bridge needs Node.js (https://nodejs.org). "
              "API-key providers (anthropic/openai/gemini) and ollama "
              "work without it.")
        return 1
    script = os.path.join(os.path.dirname(__file__), "bridge",
                          "claude_service.js")
    env = dict(os.environ)
    if args.port:
        env["BRIDGE_PORT"] = str(args.port)
    return subprocess.call([node, script], env=env)


def cmd_seed_demo(args) -> int:
    if args.data_dir:
        os.environ["CODEFORGE_DATA_DIR"] = args.data_dir
    from codeforge.container import Container
    from codeforge.demo import seed_demo
    result = seed_demo(Container())
    print(result)
    return 0


def cmd_seed_client(args) -> int:
    if args.data_dir:
        os.environ["CODEFORGE_DATA_DIR"] = args.data_dir
    from codeforge.container import Container
    from codeforge.offers import seed_client
    try:
        result = seed_client(Container(), args.offer, args.repo or "",
                             goal=args.goal or "", brand=args.brand or "",
                             schedule=not args.no_schedule,
                             docs=args.docs or "", kb_scope=args.kb_scope or "")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result)
    if result.get("share_url"):
        print(f"share link: {result['share_url']}")
    return 0


def _cmd_container(args) -> "object":
    """Build the container the same way every other CLI command does:
    `--data-dir` (if given) sets the env var Settings() reads before
    construction."""
    if args.data_dir:
        os.environ["CODEFORGE_DATA_DIR"] = args.data_dir
    from codeforge.container import Container
    return Container()


def cmd_share(args) -> int:
    if not args.share_command:
        print("usage: codeforge share {create,list,revoke} ...", file=sys.stderr)
        return 1
    return {"create": cmd_share_create, "list": cmd_share_list,
            "revoke": cmd_share_revoke}[args.share_command](args)


def cmd_share_create(args) -> int:
    container = _cmd_container(args)

    if args.repo:
        try:
            container.pipeline.get_repo(args.repo)
        except KeyError:
            print(f"error: repo {args.repo!r} not found", file=sys.stderr)
            return 1

    kwargs = {"repo_id": args.repo or "", "kb_scope": args.kb_scope or "",
             "ttl_days": args.expires_days or 0.0}
    if args.no_leads:
        # `capture_leads` is landing concurrently on ShareService.create();
        # only pass it if this checkout's signature actually accepts it, so
        # --no-leads degrades to a silent no-op instead of a crash on an
        # older ShareService.
        params = inspect.signature(container.shares.create).parameters
        accepts_kw = "capture_leads" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_kw:
            kwargs["capture_leads"] = False
    try:
        try:
            share = container.shares.create(args.label, **kwargs)
        except TypeError:
            # Defensive fallback in case the signature check above guessed
            # wrong about capture_leads' shape.
            kwargs.pop("capture_leads", None)
            share = container.shares.create(args.label, **kwargs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    token = share["token"]
    url = container.public_url(f"/s/{token}")
    snippet = share.get("embed_snippet") or share.get("embed")
    if not snippet:
        embed_url = container.public_url(f"/embed/{token}.js")
        snippet = f'<script src="{embed_url}" async></script>'

    print(f"share created: {share['share_id']}  ({share['label']})")
    print(f"url:   {url}")
    print(f"embed: {snippet}")
    print()
    print(f"token: {token}")
    print("this token is shown exactly once — only its SHA-256 hash is "
         "stored, so save it now; it cannot be recovered later.")
    return 0


def cmd_share_list(args) -> int:
    container = _cmd_container(args)
    shares = container.shares.list()
    if not shares:
        print("no shares.")
        return 0

    def fmt_ts(ts) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "—"

    cols = ("id", "label", "target", "created", "expires", "revoked", "last used")
    rows = []
    for rec in shares:
        target = rec.get("repo_id") or ""
        if rec.get("kb_scope"):
            target = f"{target}+kb:{rec['kb_scope']}" if target else f"kb:{rec['kb_scope']}"
        rows.append((rec["share_id"], rec["label"], target or "—",
                    fmt_ts(rec.get("created_at")),
                    fmt_ts(rec.get("expires_at")) if rec.get("expires_at") else "never",
                    str(bool(rec.get("revoked"))),
                    fmt_ts(rec.get("last_used_at"))))
    widths = [max(len(cols[i]), *(len(r[i]) for r in rows)) for i in range(len(cols))]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    return 0


def cmd_share_revoke(args) -> int:
    container = _cmd_container(args)
    if not container.shares.revoke(args.share_id):
        print(f"error: share {args.share_id!r} not found", file=sys.stderr)
        return 1
    print(f"revoked share {args.share_id}")
    return 0


def cmd_evidence(args) -> int:
    """`codeforge evidence verify PACK.json [--key BASE64]` — offline, no server."""
    if args.evidence_command != "verify":
        print("usage: codeforge evidence verify PACK.json [--key BASE64_PUBLIC_KEY]")
        return 2
    from codeforge.trust.evidence import _main
    return _main(["verify", args.pack] + (["--key", args.key] if args.key else []))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="codeforge", description="CodeForge — AI engineering platform")
    parser.add_argument("--version", action="version",
                        version=f"codeforge {__version__}")
    sub = parser.add_subparsers(dest="command")

    start = sub.add_parser("start", help="start the server (default)")
    for p in (parser, start):   # allow flags with or without the subcommand
        p.add_argument("--port", type=int, help="HTTP port (default 8100)")
        p.add_argument("--host", help="bind host (default 127.0.0.1)")
        p.add_argument("--data-dir", help="data directory")
        p.add_argument("--provider",
                       help="LLM provider (anthropic/openai/gemini/ollama/"
                            "bridge/codex/mock)")
        p.add_argument("--demo", action="store_true",
                       help="seed the guided-demo workspace on startup")
        p.add_argument("--no-browser", action="store_true",
                       help="don't open the UI in a browser")

    stop = sub.add_parser("stop", help="stop a running server")
    stop.add_argument("--data-dir", help="data directory")
    status = sub.add_parser("status", help="show whether the server runs")
    status.add_argument("--data-dir", help="data directory")
    demo = sub.add_parser("seed-demo", help="seed the demo workspace")
    demo.add_argument("--data-dir", help="data directory")
    client = sub.add_parser(
        "seed-client", help="provision a client engagement: repo-based offers "
                            "register + index the repo and install workflows; "
                            "the knowledge-assistant offer ingests documents "
                            "and mints a share link")
    client.add_argument("--offer", required=True,
                        help="security-review | code-review-board | "
                             "release-readiness | ticket-to-pr | "
                             "knowledge-assistant")
    client.add_argument("--repo",
                        help="local path, GitHub URL, or registered repo name "
                             "(repo-based offers)")
    client.add_argument("--docs",
                        help="folder of documents to ingest "
                             "(knowledge-assistant offer)")
    client.add_argument("--kb-scope", choices=["personal", "team", "org"],
                        help="knowledge scope to ingest into "
                             "(knowledge-assistant offer; default: org)")
    client.add_argument("--goal", help="override the offer's default goal "
                                       "(repo-based offers)")
    client.add_argument("--brand", help="white-label product name for this deployment")
    client.add_argument("--no-schedule", action="store_true",
                        help="install workflows only, no recurring runs "
                             "(repo-based offers)")
    client.add_argument("--data-dir", help="data directory")

    share = sub.add_parser("share", help="manage shareable read-only chat links")
    share_sub = share.add_subparsers(dest="share_command")

    share_create = share_sub.add_parser(
        "create", help="mint a share link over a repo and/or knowledge scope")
    share_create.add_argument("--label", required=True,
                              help="human-readable name for this link")
    share_create.add_argument("--repo", help="registered repo id to ground answers in")
    share_create.add_argument("--kb-scope", choices=["personal", "team", "org"],
                              help="knowledge scope to ground answers in")
    share_create.add_argument("--expires-days", type=float, default=0.0,
                              help="link expires after N days (default: never)")
    share_create.add_argument("--no-leads", action="store_true",
                              help="don't ask visitors for contact info before "
                                   "the first answer (if supported)")
    share_create.add_argument("--data-dir", help="data directory")

    share_list = share_sub.add_parser("list", help="list share links")
    share_list.add_argument("--data-dir", help="data directory")

    share_revoke = share_sub.add_parser("revoke", help="revoke a share link")
    share_revoke.add_argument("share_id")
    share_revoke.add_argument("--data-dir", help="data directory")

    evidence = sub.add_parser("evidence", help="work with signed evidence packs")
    evidence_sub = evidence.add_subparsers(dest="evidence_command")
    verify = evidence_sub.add_parser(
        "verify", help="check a pack's hash and Ed25519 signature offline")
    verify.add_argument("pack", help="evidence pack JSON file")
    verify.add_argument("--key", help="base64 public key you expect it to be signed with "
                                      "(from GET /api/evidence/public-key)")

    bridge = sub.add_parser(
        "bridge", help="run the bundled local bridge for the bridge/codex "
                       "providers (needs Node.js + a signed-in CLI)")
    bridge.add_argument("--port", type=int, help="bridge port (default 3998)")

    args = parser.parse_args(argv)
    command = args.command or "start"
    return {"start": cmd_start, "stop": cmd_stop, "status": cmd_status,
            "seed-demo": cmd_seed_demo, "seed-client": cmd_seed_client,
            "share": cmd_share, "bridge": cmd_bridge,
            "evidence": cmd_evidence}[command](args)


if __name__ == "__main__":
    sys.exit(main())
