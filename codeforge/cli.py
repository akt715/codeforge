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
        result = seed_client(Container(), args.offer, args.repo,
                             goal=args.goal or "", brand=args.brand or "",
                             schedule=not args.no_schedule)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result)
    return 0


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
        "seed-client", help="provision a client engagement: register + index "
                            "the repo, install the offer's workflows, wire "
                            "the recurring report schedule")
    client.add_argument("--offer", required=True,
                        help="security-review | code-review-board | "
                             "release-readiness | ticket-to-pr")
    client.add_argument("--repo", required=True,
                        help="local path, GitHub URL, or registered repo name")
    client.add_argument("--goal", help="override the offer's default goal")
    client.add_argument("--brand", help="white-label product name for this deployment")
    client.add_argument("--no-schedule", action="store_true",
                        help="install workflows only, no recurring runs")
    client.add_argument("--data-dir", help="data directory")
    bridge = sub.add_parser(
        "bridge", help="run the bundled local bridge for the bridge/codex "
                       "providers (needs Node.js + a signed-in CLI)")
    bridge.add_argument("--port", type=int, help="bridge port (default 3998)")

    args = parser.parse_args(argv)
    command = args.command or "start"
    return {"start": cmd_start, "stop": cmd_stop, "status": cmd_status,
            "seed-demo": cmd_seed_demo, "seed-client": cmd_seed_client,
            "bridge": cmd_bridge}[command](args)


if __name__ == "__main__":
    sys.exit(main())
