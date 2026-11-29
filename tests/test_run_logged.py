import importlib.util
import io
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("run_logged", Path(__file__).parent.parent / "scripts" / "run_logged.py")
run_logged = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_logged)


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repos(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    (origin / "requirements.txt").write_text("a==1\n")
    git(origin, "add", "."); git(origin, "commit", "-qm", "one")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    monkeypatch.setattr(run_logged, "ROOT", str(clone))
    return origin, clone


def test_detached_checkout_moves_to_latest_origin_main(repos, monkeypatch):
    origin, clone = repos
    git(clone, "checkout", "-q", "--detach")
    (origin / "new.txt").write_text("x")
    git(origin, "add", "."); git(origin, "commit", "-qm", "two")
    log = io.StringIO()
    run_logged.sync_to_origin_main(log)
    assert (clone / "new.txt").exists()
    assert f"code: origin/main {git(origin, 'rev-parse', '--short', 'HEAD')}" in log.getvalue()


def test_a_branch_checkout_is_left_alone(repos):
    origin, clone = repos
    (origin / "new.txt").write_text("x")
    git(origin, "add", "."); git(origin, "commit", "-qm", "two")
    log = io.StringIO()
    run_logged.sync_to_origin_main(log)
    assert not (clone / "new.txt").exists() and log.getvalue() == ""


def test_failed_fetch_warns_and_runs_last_fetched_main(repos):
    origin, clone = repos
    git(clone, "checkout", "-q", "--detach")
    git(clone, "remote", "set-url", "origin", str(origin) + "-gone")
    log = io.StringIO()
    run_logged.sync_to_origin_main(log)
    assert "WARNING git fetch failed" in log.getvalue() and "code: origin/main" in log.getvalue()
