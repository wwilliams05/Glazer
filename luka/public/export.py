"""Publish receipts: every complete prediction goes to the public `receipts` branch before tip-off.

A receipt is one immutable JSON file of our own data (prediction, 80% range, strike chances,
drivers, listed strikes, Luka's template lines). Never venue prices (eng review D21).

    games/<game_id>/pregame-m2.json        one per model version, only once it has PTS, REB and AST
    games/<game_id>/pregame-m2.json.ots    OpenTimestamps proof of that exact file
    games/<game_id>/result.json            after scoring (void-aware)
    index.json                             game ids, tip-offs and file paths only

How it writes (D9, D27): the GitHub Contents API, create-only. A PUT with no `sha` can't replace
an existing file (GitHub answers 422), so write-once is enforced by GitHub, not just by this
code, and nothing touches the working tree. Each run lists the branch once (one git-tree call)
and publishes whatever the database has that the tree doesn't: an idempotent sweep, so a missed
run, a laptop asleep or a GitHub outage is caught up by any later run.

    python -m luka.public.export --dry-run --game-id 0022600310   # print the exact bytes, publish nothing
    python -m luka.public.export                                  # publish what's pending (needs a token)
"""
import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import requests

from luka.public import voice

SCHEMA_VERSION = 1
RECEIPTS_BRANCH = "receipts"
DEFAULT_REPO = "wwilliams05/Glazer"
API = "https://api.github.com"
PLAYER = "Luka Dončić"
STATS = voice.STAT_ORDER
# Only games tipping off at or after this get receipts. The first real receipt is LAL @ HOU
# (2026-12-01 00:30 UTC), so everything before it, including earlier predictions in the
# database, is never published. Override with RECEIPTS_FROM (ISO date) in tests.
PUBLISH_FROM = datetime(2026, 11, 30, tzinfo=timezone.utc)

TOKEN_WARN_DAYS = 14   # print a warning every run from here on (D28)
TOKEN_FAIL_DAYS = 3    # exit 1 from here on
TASK_LIMIT_S = 300     # the Windows task's limit; Actions' timeout matches (predict.TASK_LIMIT_S)
EXPORT_MARGIN_S = 10
CONFLICT_RETRIES = 4
HTTP_TIMEOUT_S = 20
CALENDARS = ("https://alice.btc.calendar.opentimestamps.org",
             "https://bob.btc.calendar.opentimestamps.org",
             "https://finney.calendar.eternitywall.com")


class ExportError(RuntimeError):
    """Something stopped the export; the message is safe to log (never contains the token)."""


# ---- Serializing ------------------------------------------------------------------------

def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def iso(dt: datetime) -> str:
    """UTC, whole seconds, always the same shape (rounded down, so 'before as_of' stays true)."""
    return _utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(obj):
    """Make the receipt JSON-stable: datetimes as ISO text, floats rounded to 6 places."""
    if isinstance(obj, datetime):
        return iso(obj)
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def serialize(obj: dict) -> bytes:
    """Byte-stable JSON: sorted keys, 2-space indent, UTF-8, trailing newline. The same receipt
    always gives the same bytes, so the laptop and Actions both writing it is a no-op."""
    return (json.dumps(_clean(obj), sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def blob_sha(data: bytes) -> str:
    """The git blob id GitHub shows in a tree listing, so we can compare without downloading."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ---- Building receipts ------------------------------------------------------------------

def pregame_path(game_id: str, model_version: str) -> str:
    return f"games/{game_id}/pregame-{model_version}.json"


def result_path(game_id: str) -> str:
    return f"games/{game_id}/result.json"


def _stat_entry(doc: dict) -> dict:
    """One stat of a receipt. Whitelisted field by field, so nothing else (a venue price, a raw
    API payload) can ever ride along from the database document."""
    market = doc.get("market")
    if market is not None and _utc(market["snapshot_at"]) > _utc(doc["as_of"]):
        raise ExportError(f"{doc['game_id']} {doc['stat']}: market snapshot is after as_of")
    return {
        "prediction": doc["prediction"],
        "baseline": doc["baseline"],
        "range": {"level": doc["range"]["level"], "low": doc["range"]["low"], "high": doc["range"]["high"]},
        "strike_probs": [{"strike": r["strike"], "p_at_least": r["p_at_least"]} for r in doc["strike_probs"]],
        "drivers": [{"feature": d["feature"], "label": d["label"], "value": d["value"], "effect": d["effect"]}
                    for d in doc["drivers"]],
        "model_kind": doc["model"]["kind"],
        "listed_strikes": None if market is None else {
            "venue": market["venue"], "snapshot_at": market["snapshot_at"], "strikes": list(market["strikes"])},
    }


def _complete(docs_by_stat: dict[str, dict]) -> bool:
    return set(docs_by_stat) == set(STATS)


def pregame_receipt(docs_by_stat: dict[str, dict], now: datetime) -> dict:
    """The receipt for one model version of one game. late = published at or after tip-off."""
    if not _complete(docs_by_stat):
        raise ExportError(f"incomplete prediction (have {sorted(docs_by_stat)}); no receipt for a partial model")
    docs = [docs_by_stat[s] for s in STATS]
    first = docs[0]
    tip_off = min(_utc(d["tip_off"]) for d in docs)
    stats = {s: _stat_entry(docs_by_stat[s]) for s in STATS}
    return {
        "schema_version": SCHEMA_VERSION, "kind": "pregame",
        "game_id": first["game_id"], "game_key": first["game_key"], "model_version": first["model_version"],
        "player": PLAYER,
        "as_of": max(_utc(d["as_of"]) for d in docs),
        "tip_off": tip_off,
        "late": _utc(now) >= tip_off,
        "stats": stats,
        "luka": voice.pregame_lines(first["game_id"], first["model_version"], stats),
    }


def result_receipt(versions: dict[str, dict[str, dict]]) -> dict | None:
    """The game's result from its scored predictions: {model_version: {stat: doc}}.

    None until every prediction of every complete version is scored. Void only if all are void.
    """
    docs = [d for by_stat in versions.values() for d in by_stat.values()]
    if not docs or any("scored_at" not in d for d in docs):
        return None
    first = docs[0]
    base = {"schema_version": SCHEMA_VERSION, "kind": "result", "game_id": first["game_id"],
            "game_key": first["game_key"], "tip_off": min(_utc(d["tip_off"]) for d in docs)}
    voids = [bool(d.get("void")) for d in docs]
    if all(voids):
        reasons = {d.get("void_reason", "voided") for d in docs}
        reason = sorted(reasons)[0]
        return {**base, "void": True, "void_reason": reason,
                "luka": voice.result_lines(first["game_id"], "all", {}, void_reason=reason)}
    if any(voids):
        return None  # mixed: wait (shouldn't happen; one game has one reason)
    actual = {s: next(by_stat[s]["actual"] for by_stat in versions.values()) for s in STATS}
    models = {}
    for mv, by_stat in sorted(versions.items()):
        stats = {s: {**_stat_entry(by_stat[s]), "actual": by_stat[s]["actual"]} for s in STATS}
        models[mv] = {
            "stats": {s: {"error": by_stat[s]["error"], "in_range": by_stat[s]["in_range"], "rps": by_stat[s]["rps"]}
                      for s in STATS},
            "luka": voice.result_lines(first["game_id"], mv, stats),
        }
    return {**base, "void": False, "actual": actual, "models": models}


def same_receipt(a: bytes, b: bytes) -> bool:
    """Two writers can build the same receipt a moment apart, one just before tip-off and one just
    after; only the `late` flag can differ then. Compare everything else."""
    try:
        ja, jb = json.loads(a), json.loads(b)
    except ValueError:
        return False
    ja.pop("late", None)
    jb.pop("late", None)
    return ja == jb


def build_index(tree_paths: set[str], meta: dict[str, tuple[str, datetime]]) -> dict:
    """index.json: a table of contents (game ids, tip-offs, file paths). No predictions, results or
    record numbers, so the site must compute everything from the immutable files (D24)."""
    files: dict[str, list[str]] = {}
    for p in tree_paths:
        parts = p.split("/")
        if len(parts) == 3 and parts[0] == "games" and parts[1] in meta:
            files.setdefault(parts[1], []).append(p)
    games = [{"game_id": gid, "game_key": meta[gid][0], "tip_off": meta[gid][1], "files": sorted(ps)}
             for gid, ps in files.items()]
    games.sort(key=lambda g: (_utc(g["tip_off"]), g["game_id"]))
    return {"schema_version": SCHEMA_VERSION, "games": games}


# ---- The database side ------------------------------------------------------------------

def publish_from(env=None) -> datetime:
    raw = (env if env is not None else os.environ).get("RECEIPTS_FROM")
    return _utc(datetime.fromisoformat(raw)) if raw else PUBLISH_FROM


def fetch_groups(db, since: datetime, game_id: str | None = None) -> dict[str, dict[str, dict[str, dict]]]:
    """Prediction docs grouped {game_id: {model_version: {stat: doc}}} for games at/after `since`."""
    q = {"game_id": game_id} if game_id else {"tip_off": {"$gte": since}}
    groups: dict = {}
    for d in db.predictions.find(q):
        groups.setdefault(d["game_id"], {}).setdefault(d["model_version"], {})[d["stat"]] = d
    return groups


def complete_versions(by_version: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    return {mv: by_stat for mv, by_stat in by_version.items() if _complete(by_stat)}


# ---- GitHub -----------------------------------------------------------------------------

class GitHub:
    """The few Contents/Trees API calls the exporter needs. Create-only writes."""

    def __init__(self, repo: str, token: str, branch: str = RECEIPTS_BRANCH, session=None, sleep=time.sleep):
        self.repo, self.branch, self.sleep = repo, branch, sleep
        self.session = session or requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "receipts-exporter"})

    def _call(self, method: str, path: str, **kw) -> requests.Response:
        try:
            return self.session.request(method, f"{API}/repos/{self.repo}{path}", timeout=HTTP_TIMEOUT_S, **kw)
        except requests.RequestException as e:
            raise ExportError(f"GitHub request failed: {type(e).__name__}") from None

    def list_tree(self) -> dict[str, str]:
        """{path: blob sha} for every file on the branch: the record of what is published."""
        r = self._call("GET", f"/git/trees/{self.branch}", params={"recursive": "1"})
        if r.status_code != 200:
            raise ExportError(f"listing {self.branch} failed: HTTP {r.status_code}")
        body = r.json()
        if body.get("truncated"):
            raise ExportError(f"{self.branch} tree listing was truncated")
        return {t["path"]: t["sha"] for t in body["tree"] if t["type"] == "blob"}

    def get_file(self, path: str) -> tuple[bytes, str]:
        r = self._call("GET", f"/contents/{path}", params={"ref": self.branch},
                       headers={"Accept": "application/vnd.github.raw+json"})
        if r.status_code != 200:
            raise ExportError(f"reading {path} failed: HTTP {r.status_code}")
        return r.content, blob_sha(r.content)

    def _put(self, path: str, data: bytes, message: str, sha: str | None) -> requests.Response:
        body = {"message": message, "branch": self.branch, "content": base64.b64encode(data).decode("ascii")}
        if sha:
            body["sha"] = sha
        return self._call("PUT", f"/contents/{path}", json=body)

    def create_file(self, path: str, data: bytes, message: str) -> str:
        """'created', or 'exists' if GitHub refused because the file is already there (422).
        A 409 (branch head moved under a concurrent write) is retried a few times."""
        for attempt in range(CONFLICT_RETRIES):
            r = self._put(path, data, message, None)
            if r.status_code == 201:
                return "created"
            if r.status_code == 422 and "sha" in r.text:
                return "exists"
            if r.status_code == 409:
                self.sleep(1 + attempt)
                continue
            raise ExportError(f"creating {path} failed: HTTP {r.status_code}")
        raise ExportError(f"creating {path} kept conflicting (HTTP 409)")

    def update_file(self, path: str, data: bytes, sha: str, message: str) -> None:
        """Only index.json is ever updated. On a conflict, re-read its sha and try again."""
        for attempt in range(CONFLICT_RETRIES):
            r = self._put(path, data, message, sha)
            if r.status_code in (200, 201):
                return
            if r.status_code in (409, 422):
                self.sleep(1 + attempt)
                _, sha = self.get_file(path)
                continue
            raise ExportError(f"updating {path} failed: HTTP {r.status_code}")
        raise ExportError(f"updating {path} kept conflicting")


# ---- Token and time ---------------------------------------------------------------------

def token_status(env, today: date) -> tuple[str | None, list[str], bool]:
    """(token, warnings, ok). Actions uses its built-in GITHUB_TOKEN. The laptop uses a
    fine-grained token with an expiry date kept next to it: warn from 14 days out, not-ok from
    3 days out (so a real failure still stands out in the task's exit status)."""
    if env.get("GITHUB_ACTIONS") == "true":
        token = env.get("GITHUB_TOKEN")
        return token, ([] if token else ["GITHUB_TOKEN is not set (the workflow needs permissions: contents: write)"]), bool(token)
    token = env.get("GLAZER_RECEIPTS_TOKEN")
    if not token:
        return None, ["GLAZER_RECEIPTS_TOKEN is not set in .env; can't publish receipts"], False
    raw = env.get("GLAZER_RECEIPTS_TOKEN_EXPIRES")
    try:
        expires = date.fromisoformat(raw or "")
    except ValueError:
        return token, ["GLAZER_RECEIPTS_TOKEN_EXPIRES is missing or not a date (YYYY-MM-DD); can't warn before it expires"], False
    days = (expires - today).days
    if days <= TOKEN_FAIL_DAYS:
        return token, [f"the receipts token expires {expires} ({days} days left): renew it now"], False
    if days <= TOKEN_WARN_DAYS:
        return token, [f"the receipts token expires {expires} ({days} days left): renew it soon"], True
    return token, [], True


def time_left(env=None) -> float:
    """Seconds left in the scheduled task's 5 minutes (scripts/run_logged.py sets the start)."""
    started = (env if env is not None else os.environ).get("GLAZER_TASK_STARTED")
    return TASK_LIMIT_S - (time.time() - float(started)) if started else 600.0


def ots_stamp(data: bytes) -> bytes:
    """An OpenTimestamps proof (.ots) of `data`: its SHA-256 goes to free public calendar servers,
    which promise to anchor it in Bitcoin within hours. The proof is pending until then; anyone
    can run `ots upgrade` on it later. Uses the library, because the `ots` command fails on Windows
    (python-bitcoinlib can't find OpenSSL)."""
    from opentimestamps.calendar import RemoteCalendar
    from opentimestamps.core.op import OpSHA256
    from opentimestamps.core.serialize import BytesSerializationContext
    from opentimestamps.core.timestamp import DetachedTimestampFile

    file_ts = DetachedTimestampFile.from_fd(OpSHA256(), io.BytesIO(data))
    accepted = 0
    for url in CALENDARS:
        try:
            file_ts.timestamp.merge(RemoteCalendar(url).submit(file_ts.timestamp.msg, timeout=15))
            accepted += 1
        except Exception as e:  # a calendar being down must not stop the others
            print(f"  calendar {url} said no: {type(e).__name__}")
    if not accepted:
        raise ExportError("no OpenTimestamps calendar accepted the hash")
    ctx = BytesSerializationContext()
    file_ts.serialize(ctx)
    return ctx.getbytes()


# ---- The sweep --------------------------------------------------------------------------

def publish_pending(groups: dict, gh, tree: dict[str, str], now: datetime, which=("pregame", "result"),
                    stamp=ots_stamp, out_of_time=lambda: False) -> bool:
    """Publish every receipt the database has and `tree` (the branch listing) doesn't.

    groups: {game_id: {model_version: {stat: prediction doc}}}. Mutates `tree` as files appear.
    Returns False if anything failed; the next run retries (the sweep is idempotent).
    """
    ok = True
    counts = {"pregame": 0, "result": 0, "ots": 0}
    meta: dict[str, tuple[str, datetime]] = {}
    games = sorted(groups.items(), key=lambda kv: (min(_utc(d["tip_off"]) for v in kv[1].values() for d in v.values()), kv[0]))
    for gid, by_version in games:
        first = next(iter(next(iter(by_version.values())).values()))
        meta[gid] = (first["game_key"], min(_utc(d["tip_off"]) for v in by_version.values() for d in v.values()))

    def publish(path: str, data: bytes, message: str, mode: str) -> bool:
        """Create-only. If the file is already there (422): identical content counts as published;
        mode "receipt" also forgives a different `late` flag; mode "any" accepts whatever is there
        (a proof stamped by the other writer); never overwritten either way."""
        outcome = gh.create_file(path, data, message)
        if outcome == "created":
            tree[path] = blob_sha(data)
            return True
        existing, sha = gh.get_file(path)
        tree[path] = sha
        if mode == "any" or existing == data or (mode == "receipt" and same_receipt(existing, data)):
            return True
        print(f"  ERROR {path} already exists with different content; not overwriting")
        return False

    if "pregame" in which:
        for gid, by_version in games:
            for mv, by_stat in sorted(complete_versions(by_version).items()):
                path = pregame_path(gid, mv)
                if path in tree:
                    continue
                if out_of_time():
                    print("  export: out of time; the next run continues")
                    return False
                try:
                    receipt = pregame_receipt(by_stat, now)
                    published = publish(path, serialize(receipt), f"Receipt {receipt['game_key']} {mv}", "receipt")
                except ExportError as e:
                    print(f"  ERROR {path}: {e}")
                    ok = False
                    continue
                if published:
                    counts["pregame"] += 1
                    print(f"  published {path}" + ("  (LATE: after tip-off)" if receipt["late"] else ""))
                else:
                    ok = False
        # Proofs after all receipts are out: stamping talks to slow third-party servers.
        for gid, by_version in games:
            for mv in sorted(complete_versions(by_version)):
                path = pregame_path(gid, mv)
                if path not in tree or path + ".ots" in tree:
                    continue
                if out_of_time():
                    print("  export: out of time; the next run continues")
                    return False
                try:
                    data, _ = gh.get_file(path)  # stamp the bytes GitHub holds, not our copy
                    publish(path + ".ots", stamp(data), f"Timestamp proof {gid} {mv}", "any")
                    counts["ots"] += 1
                except Exception as e:  # a calendar outage never blocks a receipt; retried next run
                    print(f"  timestamp for {path} failed ({type(e).__name__}: {e}); will retry")

    if "result" in which:
        for gid, by_version in games:
            path = result_path(gid)
            if path in tree:
                continue
            try:
                result = result_receipt(complete_versions(by_version))
                if result is None:
                    continue
                if out_of_time():
                    print("  export: out of time; the next run continues")
                    return False
                if publish(path, serialize(result), f"Result {result['game_key']}", "exact"):
                    counts["result"] += 1
                    print(f"  published {path}" + ("  (void)" if result["void"] else ""))
                else:
                    ok = False
            except ExportError as e:
                print(f"  ERROR {path}: {e}")
                ok = False

    try:
        built = build_index(set(tree), meta)
        index = serialize(built)
        if (built["games"] or "index.json" in tree) and tree.get("index.json") != blob_sha(index):
            if "index.json" in tree:
                gh.update_file("index.json", index, tree["index.json"], "Update index")
            elif gh.create_file("index.json", index, "Add index") == "exists":
                _, sha = gh.get_file("index.json")
                gh.update_file("index.json", index, sha, "Update index")
            tree["index.json"] = blob_sha(index)
    except ExportError as e:
        print(f"  ERROR index.json: {e}")
        ok = False
    print(f"export: {counts['pregame']} pregame, {counts['result']} result, {counts['ots']} proof(s) published")
    return ok


def run(db, which=("pregame", "result"), now: datetime | None = None, env=None, gh=None, stamp=ots_stamp,
        today: date | None = None) -> bool:
    """The task hook: publish what's pending. Returns False on any failure or an expiring token.
    Never raises, so it can't take down the snapshot or game-log task that calls it."""
    env = os.environ if env is None else env
    now = now or datetime.now(timezone.utc)
    try:
        token, warnings, token_ok = token_status(env, today or now.date())
        for w in warnings:
            print(f"  WARNING export: {w}")
        if not token:
            return False
        gh = gh or GitHub(env.get("GITHUB_REPOSITORY") or DEFAULT_REPO, token)
        groups = fetch_groups(db, publish_from(env))
        tree = gh.list_tree()
        ok = publish_pending(groups, gh, tree, now, which, stamp, lambda: time_left(env) < EXPORT_MARGIN_S)
        return ok and token_ok
    except Exception as e:
        print(f"  ERROR export: {type(e).__name__}: {e}")
        return False


def dry_run(db, game_id: str | None = None, now: datetime | None = None, out=None) -> int:
    """Print the exact files that would be published (name, then bytes). Publishes nothing and
    needs no token. Returns how many files were printed. `late` is judged against now."""
    out = out or sys.stdout
    now = now or datetime.now(timezone.utc)
    groups = fetch_groups(db, publish_from(), game_id)
    n = 0
    for gid, by_version in sorted(groups.items()):
        for mv, by_stat in sorted(by_version.items()):
            if not _complete(by_stat):
                print(f"-- {gid} {mv}: no receipt (has {sorted(by_stat)}, needs {list(STATS)})", file=out)
                continue
            data = serialize(pregame_receipt(by_stat, now))
            print(f"== {pregame_path(gid, mv)} ({len(data)} bytes, git blob {blob_sha(data)[:10]})", file=out)
            out.write(data.decode("utf-8"))
            n += 1
        result = result_receipt(complete_versions(by_version))
        if result is not None:
            data = serialize(result)
            print(f"== {result_path(gid)} ({len(data)} bytes)", file=out)
            out.write(data.decode("utf-8"))
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the receipts that would be published; publish nothing")
    parser.add_argument("--game-id", help="with --dry-run: this game only, even before the first-receipt cutoff")
    args = parser.parse_args()
    if args.game_id and not args.dry_run:
        parser.error("--game-id only works with --dry-run")
    sys.stdout.reconfigure(encoding="utf-8")

    from luka.db.client import get_db

    db = get_db()
    if args.dry_run:
        n = dry_run(db, args.game_id)
        print(f"-- {n} file(s) would be published; nothing was sent", file=sys.stderr)
        sys.exit(0)
    sys.exit(0 if run(db) else 1)


if __name__ == "__main__":
    main()
