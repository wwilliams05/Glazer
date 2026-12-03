"""Run a luka module with its output appended to a log file.

For Windows scheduled tasks started with pythonw.exe, which opens no console window
(so nothing flashes on screen every 15 minutes) but also has nowhere to print.

    pythonw scripts/run_logged.py <log file> <module> [args...]
    pythonw scripts/run_logged.py markets.log luka.ingest.markets
"""
import contextlib
import os
import runpy
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Windows starts a missed task the moment the laptop wakes, often before Wi-Fi has
# reconnected, and the first DNS lookup fails. Wait for DNS before running.
NETWORK_PROBE_HOST = "api.elections.kalshi.com"
NETWORK_WAIT_S = 180

# pythonw has no console, so on Windows each console program it starts (git, pip) would
# open a window of its own. This flag stops that; it is 0 (no effect) on other systems.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def wait_for_network(timeout_s: float = NETWORK_WAIT_S, step_s: float = 10) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            socket.getaddrinfo(NETWORK_PROBE_HOST, 443)
            return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(step_s)


def _git(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                          creationflags=NO_WINDOW)


def sync_to_origin_main(log) -> None:
    """In the detached "Glazer-main" checkout the scheduled tasks run from, move to the latest
    origin/main before running, so only code that reached main ever publishes a receipt.

    Does nothing in a normal working folder (a branch is checked out there). If the fetch fails,
    run the last-fetched main and say so. If requirements.txt changed, reinstall into this
    checkout's own .venv, because a new dependency arriving via main would otherwise break the task.
    """
    try:
        if _git("symbolic-ref", "-q", "HEAD").returncode == 0:
            return  # on a branch: a development folder, leave it alone
        before = _git("show", "HEAD:requirements.txt").stdout
        fetched = _git("fetch", "--quiet", "origin", "main")
        if fetched.returncode != 0:
            log.write(f"WARNING git fetch failed ({fetched.stderr.strip()[:200]}); running the last-fetched main\n")
        elif (moved := _git("checkout", "--quiet", "--detach", "origin/main")).returncode != 0:
            log.write(f"WARNING could not move to origin/main ({moved.stderr.strip()[:200]}); running what is checked out\n")
        after = _git("show", "HEAD:requirements.txt").stdout
        if after != before:
            log.write("requirements.txt changed; installing\n")
            pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                                 cwd=ROOT, capture_output=True, text=True, timeout=150, creationflags=NO_WINDOW)
            if pip.returncode != 0:
                log.write(f"WARNING pip install failed: {pip.stderr.strip()[-300:]}\n")
        log.write(f"code: origin/main {_git('rev-parse', '--short', 'HEAD').stdout.strip()}\n")
    except Exception as e:  # never stop the task over this: run what is there
        log.write(f"WARNING could not sync to origin/main: {type(e).__name__}: {e}\n")


def main() -> int:
    log_name, module, *args = sys.argv[1:]
    # When the task started, before the network wait: luka.model.predict sizes its catch-up
    # from what is left of the task's 5-minute limit.
    os.environ["GLAZER_TASK_STARTED"] = str(time.time())
    os.chdir(ROOT)  # so .env is found and the luka package imports
    sys.path.insert(0, ROOT)
    code = 0
    with open(os.path.join(ROOT, log_name), "a", encoding="utf-8") as log:
        log.write(f"---- {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC\n")
        if not wait_for_network():
            log.write(f"no network after {NETWORK_WAIT_S}s, skipped\nexit 1\n")
            return 1
        sync_to_origin_main(log)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            sys.argv = [module, *args]
            try:
                runpy.run_module(module, run_name="__main__")
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            except Exception:
                traceback.print_exc()
                code = 1
        log.write(f"exit {code}\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
