"""Luka's public voice: hand-written template lines with numbers filled in by Python.

No LLM, no API key, $0 (eng review D12). Every number a visitor reads comes from a stored
prediction, because a template can only reach a number through a named slot:

    "{pts.pred}"  ->  "36.1"        {s.range}  ->  "25.8 to 46.8"

Rules enforced by `check_template` (and by the tests, over every template below):
- every `{slot}` must be a known slot name,
- no digit may appear outside a slot (so a template can't hard-code a number),
- no banned word ("lock", "guaranteed", "can't miss", ...).

Per-stat templates are written once with the generic prefix `s.` (`{s.pred}`); `render_stat`
binds `s` to one stat. Headline templates name the stat (`{pts.pred}`).

Which variant of a template is used is a deterministic function of the game, so re-running
the export always produces the same words (receipts are byte-stable).
"""
import re
import zlib

STAT_ORDER = ("pts", "reb", "ast")  # same as luka.model.train.STATS (a test checks)
STAT_NAME = {"pts": "points", "reb": "rebounds", "ast": "assists"}
# How far from his season average counts as "leaning" (in the stat's own units), per stat.
LEAN_GAP = {"pts": 1.0, "reb": 0.5, "ast": 0.5}

BANNED = re.compile(
    r"\block\w*|\bguarantee\w*|\bcan'?t miss\b|\bsure thing\b|\bfree money\b|\bno[- ]brainer\b|\bwill (?:definitely|certainly)\b",
    re.IGNORECASE)
SLOT = re.compile(r"\{([a-z0-9_.]+)\}")
DIGIT = re.compile(r"\d")


class VoiceError(ValueError):
    """A template or a filled line broke a rule."""


# ---- Templates (edit freely: a new wording only affects receipts published after it) --------

# One sentence per stat, by how his predicted number compares with his season average.
STAT_LINES = {
    "up_big": [
        "{s.name}: I've got {s.pred}, well above my {s.baseline} season average. Range is {s.range}.",
        "Big night coming on {s.name}. I'm at {s.pred} against a {s.baseline} average, with a range of {s.range}.",
        "I'm leaning high on {s.name}: {s.pred}, about {s.gap} over my season average. The range runs {s.range}.",
    ],
    "up": [
        "{s.name}: {s.pred}, a little above my {s.baseline} average. Range {s.range}.",
        "Slightly up on {s.name}. I'm at {s.pred}, range {s.range}, against a {s.baseline} season average.",
        "I like {s.name} a touch better than usual: {s.pred}, with a range of {s.range}.",
    ],
    "even": [
        "{s.name}: right around my usual at {s.pred}, range {s.range}, season average {s.baseline}.",
        "Nothing special on {s.name}. I've got {s.pred} and a range of {s.range}.",
        "I'm not leaning on {s.name}: {s.pred} sits next to my {s.baseline} average. Range {s.range}.",
    ],
    "down": [
        "{s.name}: {s.pred}, a little under my {s.baseline} average. Range {s.range}.",
        "Slightly down on {s.name}. I'm at {s.pred}, range {s.range}, against a {s.baseline} season average.",
        "I'm shading {s.name} under my usual: {s.pred}, with a range of {s.range}.",
    ],
    "down_big": [
        "{s.name}: I've got {s.pred}, well under my {s.baseline} season average. Range is {s.range}.",
        "Quiet night ahead on {s.name}. I'm at {s.pred} against a {s.baseline} average, with a range of {s.range}.",
        "I'm leaning low on {s.name}: {s.pred}, about {s.gap} under my season average. The range runs {s.range}.",
    ],
}

# The one input that moves tonight's numbers most (largest effect across the three stats).
WHY_LINES = {
    "driver_up": [
        "The biggest push on {driver.stat} is \"{driver.label}\", which adds about {driver.effect}.",
        "What moves {driver.stat} most is \"{driver.label}\". It lifts my number by about {driver.effect}.",
        "If you want one reason: \"{driver.label}\". It's worth about {driver.effect} extra {driver.stat}.",
    ],
    "driver_down": [
        "The biggest drag on {driver.stat} is \"{driver.label}\", which takes off about {driver.effect}.",
        "What pulls {driver.stat} down most is \"{driver.label}\". It trims my number by about {driver.effect}.",
        "If you want one reason: \"{driver.label}\". It's costing about {driver.effect} {driver.stat}.",
    ],
    "no_driver": [
        "No single input moves my numbers much tonight, so I'm staying close to his season averages.",
        "Nothing stands out in the inputs, so these sit near his season averages.",
        "I can't point to one big reason tonight; these stay near his season averages.",
    ],
}

RANGE_LINES = [
    "My range on each number is {level}. That's where I expect him most nights, and some nights he won't land there. "
    "Tonight: points {pts.range}, rebounds {reb.range}, assists {ast.range}.",
    "Every number comes with a range of {level}, because a single guess hides how much a game can swing. "
    "Points {pts.range}, rebounds {reb.range}, assists {ast.range}.",
    "Think of it as a range of {level}, not a promise. Points {pts.range}, rebounds {reb.range}, assists {ast.range}.",
]

# After the game: one sentence per stat, by where the actual landed against the stored range.
RESULT_LINES = {
    "inside": [
        "{s.name}: I said {s.pred}, he had {s.actual}. That's inside my range of {s.range}.",
        "{s.name} came in at {s.actual} against my {s.pred}, inside the {s.range} range.",
        "{s.actual} {s.name}. I had {s.pred} with a range of {s.range}, so that one landed in it.",
    ],
    "above": [
        "{s.name}: he got {s.actual}, over the top of my range ({s.range}). I said {s.pred}. That's a miss.",
        "I missed on {s.name}: {s.actual} is above my range of {s.range}. I had {s.pred}.",
        "{s.actual} {s.name} blew past my {s.range} range. I'd said {s.pred}, and I got that one wrong.",
    ],
    "below": [
        "{s.name}: he finished with {s.actual}, under my range ({s.range}). I said {s.pred}. That's a miss.",
        "I missed on {s.name}: {s.actual} is below my range of {s.range}. I had {s.pred}.",
        "{s.actual} {s.name} fell short of my {s.range} range. I'd said {s.pred}, and I got that one wrong.",
    ],
}
RESULT_SUMMARY = [
    "That's {recap.inside} of {recap.total} inside my range.",
    "Score for the night: {recap.inside} of {recap.total} numbers landed in range.",
    "{recap.inside} of {recap.total} in range tonight, and the misses stay on the record.",
]
VOID_LINES = [
    "No grade for this one: {void_reason}. It doesn't count for or against me.",
    "This game is voided ({void_reason}), so it isn't scored either way.",
    "Nothing to grade here: {void_reason}. It stays out of my record.",
]


# ---- The checks ------------------------------------------------------------------------

def check_template(text: str, known: set[str]) -> None:
    """Raise VoiceError unless the template uses only known slots, no digits outside slots,
    and no banned word."""
    for name in SLOT.findall(text):
        if name not in known:
            raise VoiceError(f"unknown slot {{{name}}} in: {text!r}")
    outside = SLOT.sub("", text)
    if "{" in outside or "}" in outside:
        raise VoiceError(f"stray brace in: {text!r}")
    if DIGIT.search(outside):
        raise VoiceError(f"digit outside a slot in: {text!r}")
    if (m := BANNED.search(outside)):
        raise VoiceError(f"banned word {m.group(0)!r} in: {text!r}")


def fill(text: str, slots: dict[str, str], known: set[str] | None = None) -> str:
    """Check the template, then replace every slot with its value. Slot values may contain
    digits (that's the point) but are checked for banned words after filling."""
    check_template(text, known if known is not None else set(slots))
    out = SLOT.sub(lambda m: slots[m.group(1)], text)
    if (m := BANNED.search(out)):
        raise VoiceError(f"banned word {m.group(0)!r} in filled line: {out!r}")
    return out


def pick(variants: list[str], *key: str) -> str:
    """A stable choice among variants: same game, same words, every run."""
    return variants[zlib.crc32("|".join(key).encode()) % len(variants)]


# ---- Slots from stored prediction data -------------------------------------------------

def f1(x: float) -> str:
    return f"{x:.1f}"


def fnum(x: float) -> str:
    """An actual stat: whole number if it is one, else one decimal."""
    return str(int(x)) if float(x).is_integer() else f1(x)


def pct(p: float) -> str:
    return f"{round(p * 100)}%"


def stat_slots(stat: str, st: dict, prefix: str) -> dict[str, str]:
    """Slots for one stat under `prefix` (the stat's name, or `s`).

    st: {prediction, baseline, range: {level, low, high}, strike_probs: [{strike, p_at_least}], ...}
    """
    pred = st["prediction"]
    lo, hi = st["range"]["low"], st["range"]["high"]
    probs = {int(r["strike"]): r["p_at_least"] for r in st["strike_probs"]}
    out = {
        f"{prefix}.name": STAT_NAME[stat],
        f"{prefix}.pred": f1(pred),
        f"{prefix}.baseline": f1(st["baseline"]),
        f"{prefix}.gap": f1(abs(pred - st["baseline"])),
        f"{prefix}.low": f1(lo),
        f"{prefix}.high": f1(hi),
        f"{prefix}.range": f"{f1(lo)} to {f1(hi)}",
    }
    for k, p in probs.items():
        out[f"{prefix}.p_at_least.{k}"] = pct(p)
    if probs:
        line = min(probs, key=lambda k: (abs(k - pred), -k))  # nearest strike to the prediction
        out[f"{prefix}.line"] = str(line)
        out[f"{prefix}.p_line"] = pct(probs[line])
    if "actual" in st:
        out[f"{prefix}.actual"] = fnum(st["actual"])
    return out


def all_slots(stats: dict[str, dict]) -> dict[str, str]:
    slots = {"level": pct(next(iter(stats.values()))["range"]["level"])}
    for stat, st in stats.items():
        slots.update(stat_slots(stat, st, stat))
    return slots


def known_slot_names(stats: dict[str, dict]) -> set[str]:
    """Every slot a template may use for these stats: explicit (`pts.pred`), generic (`s.pred`),
    driver, recap and void slots."""
    names = set(all_slots(stats))
    first = next(iter(stats))
    names |= {n.replace(first + ".", "s.", 1) for n in stat_slots(first, stats[first], first)}
    names |= {"driver.stat", "driver.label", "driver.effect", "recap.inside", "recap.total", "void_reason"}
    return names


# ---- Which line, for which situation --------------------------------------------------

def lean(stat: str, st: dict) -> str:
    gap = st["prediction"] - st["baseline"]
    thr = LEAN_GAP[stat]
    if abs(gap) < thr:
        return "even"
    return ("up" if gap > 0 else "down") + ("_big" if abs(gap) >= 2 * thr else "")


def top_driver(stats: dict[str, dict]) -> tuple[str, dict] | None:
    """The single largest driver effect across the stats (ties: stat order)."""
    best = None
    for stat in STAT_ORDER:
        for d in stats.get(stat, {}).get("drivers", []):
            if best is None or abs(d["effect"]) > abs(best[1]["effect"]):
                best = (stat, d)
    return best


def pregame_lines(game_id: str, model_version: str, stats: dict[str, dict]) -> dict:
    """Luka's lines for a game, from the stored prediction only.

    Returns {"tonight": {stat: line}, "why": line, "range": line}.
    """
    slots = all_slots(stats)
    known = known_slot_names(stats)
    tonight = {}
    for stat in STAT_ORDER:
        situation = lean(stat, stats[stat])
        template = pick(STAT_LINES[situation], game_id, model_version, "tonight", stat, situation)
        generic = {**slots, **{n.replace(stat + ".", "s.", 1): v for n, v in slots.items() if n.startswith(stat + ".")}}
        tonight[stat] = _capitalize(fill(template, generic, known))
    drv = top_driver(stats)
    if drv is None:
        why = fill(pick(WHY_LINES["no_driver"], game_id, model_version, "why"), slots, known)
    else:
        stat, d = drv
        situation = "driver_up" if d["effect"] > 0 else "driver_down"
        dslots = {**slots, "driver.stat": STAT_NAME[stat], "driver.label": d["label"], "driver.effect": f1(abs(d["effect"]))}
        why = fill(pick(WHY_LINES[situation], game_id, model_version, "why", situation), dslots, known)
    return {"tonight": tonight, "why": _capitalize(why),
            "range": fill(pick(RANGE_LINES, game_id, model_version, "range"), slots, known)}


def result_lines(game_id: str, model_version: str, stats: dict[str, dict], void_reason: str | None = None) -> dict:
    """Luka's lines after the game. stats carry `actual`; void_reason set means no grade.

    Returns {"stats": {stat: line}, "summary": line} or {"void": line}.
    """
    if void_reason is not None:
        slots = {"void_reason": void_reason[:1].lower() + void_reason[1:]}
        return {"void": _capitalize(fill(pick(VOID_LINES, game_id, model_version, "void"), slots, set(slots)))}
    slots = all_slots(stats)
    known = known_slot_names(stats)
    lines, inside = {}, 0
    for stat in STAT_ORDER:
        st = stats[stat]
        where = "above" if st["actual"] > st["range"]["high"] else "below" if st["actual"] < st["range"]["low"] else "inside"
        inside += where == "inside"
        template = pick(RESULT_LINES[where], game_id, model_version, "result", stat, where)
        generic = {**slots, **{n.replace(stat + ".", "s.", 1): v for n, v in slots.items() if n.startswith(stat + ".")}}
        lines[stat] = _capitalize(fill(template, generic, known))
    rslots = {**slots, "recap.inside": str(inside), "recap.total": str(len(STAT_ORDER))}
    summary = fill(pick(RESULT_SUMMARY, game_id, model_version, "summary", str(inside)), rslots, known)
    return {"stats": lines, "summary": summary}


def _capitalize(s: str) -> str:
    return s[:1].upper() + s[1:]


def all_templates() -> list[str]:
    """Every template string, for the tests that check them all."""
    groups = [*STAT_LINES.values(), *WHY_LINES.values(), RANGE_LINES, *RESULT_LINES.values(), RESULT_SUMMARY, VOID_LINES]
    return [t for g in groups for t in g]
