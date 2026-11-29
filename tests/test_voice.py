import copy

import pytest

from luka.model.train import STATS
from luka.public import voice
from luka.public.voice import VoiceError, check_template, fill, pregame_lines, result_lines


def _stat(pred, baseline, low, high, drivers=(), actual=None):
    st = {
        "prediction": pred, "baseline": baseline,
        "range": {"level": 0.8, "low": low, "high": high},
        "strike_probs": [{"strike": k, "p_at_least": p} for k, p in
                         [(30, 0.9), (34, 0.6826), (36, 0.5), (37, 0.45), (40, 0.2), (50, 0.0)]],
        "drivers": list(drivers),
    }
    if actual is not None:
        st["actual"] = actual
    return st


DRIVER_UP = {"feature": "pts_avg10", "label": "Points, last 10 games", "value": 1.2, "effect": 1.84}
DRIVER_DOWN = {"feature": "rest_days", "label": "Days of rest", "value": 0.0, "effect": -2.31}


def stats(with_actual=False):
    return {
        "pts": _stat(36.06, 33.5, 25.79, 46.78, [DRIVER_UP, DRIVER_DOWN], 31 if with_actual else None),
        "reb": _stat(8.4, 8.3, 4.9, 12.1, [], 8 if with_actual else None),
        "ast": _stat(9.9, 8.1, 6.0, 13.5, [], 14 if with_actual else None),
    }


def test_stat_order_matches_the_model():
    assert list(voice.STAT_ORDER) == STATS


# ---- Slot filling ------------------------------------------------------------------------

def test_slots_use_one_fixed_format():
    s = voice.all_slots(stats())
    assert s["pts.pred"] == "36.1"          # stored 36.06, one decimal
    assert s["pts.range"] == "25.8 to 46.8"
    assert s["pts.baseline"] == "33.5"
    assert s["pts.p_at_least.34"] == "68%"  # stored 0.6826
    assert s["pts.line"] == "36" and s["pts.p_line"] == "50%"  # nearest strike to 36.06
    assert s["level"] == "80%"


def test_actual_slot_is_whole_when_whole():
    assert voice.fnum(31.0) == "31" and voice.fnum(31.5) == "31.5"


def test_fill_replaces_slots():
    s = voice.all_slots(stats())
    assert fill("Points {pts.pred}, range {pts.range}.", s) == "Points 36.1, range 25.8 to 46.8."


# ---- The rules ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, why", [
    ("I have {pts.nope} points", "unknown slot"),
    ("I have 36 points", "digit outside"),
    ("I have {pts.pred} points in 2 games", "digit outside"),
    ("This one is a lock: {pts.pred}", "banned word"),
    ("Guaranteed {pts.pred}", "banned word"),
    ("Can't miss at {pts.pred}", "banned word"),
    ("Stray { brace {pts.pred}", "stray brace"),
])
def test_bad_templates_are_rejected(text, why):
    with pytest.raises(VoiceError, match=why):
        check_template(text, set(voice.all_slots(stats())))


def test_words_that_only_contain_lock_are_fine():
    check_template("Around the clock, {pts.pred}.", set(voice.all_slots(stats())))


def test_digits_inside_slot_values_are_fine():
    # driver labels carry digits ("last 10 games"); they enter through a slot
    out = pregame_lines("g1", "m2", stats())
    assert "last 10 games" in out["why"] or "Days of rest" in out["why"]


def test_banned_word_in_a_filled_value_is_rejected():
    with pytest.raises(VoiceError, match="banned"):
        fill("Reason: {x}", {"x": "a lock"}, known={"x"})


def test_every_template_passes_the_rules_against_a_real_slot_set():
    """The guard for future edits: a typo'd slot, a literal number or a banned word in any
    template line fails here."""
    known = voice.known_slot_names(stats(with_actual=True))
    for t in voice.all_templates():
        check_template(t, known)


def test_every_situation_has_several_variants():
    for group in (*voice.STAT_LINES.values(), *voice.WHY_LINES.values(), *voice.RESULT_LINES.values(),
                  voice.RANGE_LINES, voice.RESULT_SUMMARY, voice.VOID_LINES):
        assert len(group) >= 3 and len(set(group)) == len(group)


# ---- Situations --------------------------------------------------------------------------

@pytest.mark.parametrize("stat, pred, base, expected", [
    ("pts", 34.8, 33.5, "up"), ("pts", 36.0, 33.5, "up_big"), ("pts", 34.0, 33.5, "even"),
    ("pts", 32.0, 33.5, "down"), ("pts", 29.0, 33.5, "down_big"),
    ("reb", 8.4, 8.3, "even"), ("reb", 9.0, 8.3, "up"), ("ast", 6.0, 8.1, "down_big"),
])
def test_lean(stat, pred, base, expected):
    assert voice.lean(stat, {"prediction": pred, "baseline": base}) == expected


def test_top_driver_is_the_largest_effect_across_stats():
    st = stats()
    assert voice.top_driver(st)[1] is DRIVER_DOWN  # |-2.31| beats 1.84
    st["pts"]["drivers"] = []
    assert voice.top_driver(st) is None


# ---- Whole-game lines --------------------------------------------------------------------

def test_pregame_lines_show_every_range_and_no_braces():
    out = pregame_lines("0022600310", "m2", stats())
    assert set(out["tonight"]) == {"pts", "reb", "ast"}
    assert "25.8 to 46.8" in out["tonight"]["pts"]
    assert "4.9 to 12.1" in out["tonight"]["reb"]
    assert "6.0 to 13.5" in out["tonight"]["ast"]
    assert "80%" in out["range"]
    assert "about 2.3" in out["why"] and "Days of rest" in out["why"]  # the down driver, abs effect
    for line in [*out["tonight"].values(), out["why"], out["range"]]:
        assert "{" not in line and not voice.BANNED.search(line)


def test_pregame_lines_are_deterministic_and_vary_by_game():
    a = pregame_lines("g1", "m2", stats())
    assert a == pregame_lines("g1", "m2", copy.deepcopy(stats()))
    seen = {pregame_lines(f"g{i}", "m2", stats())["tonight"]["pts"] for i in range(30)}
    assert len(seen) > 1


def test_no_driver_line_when_nothing_moves_the_numbers():
    st = stats()
    for s in st.values():
        s["drivers"] = []
    assert "season averages" in pregame_lines("g1", "m2", st)["why"]


def test_result_lines_inside_above_below():
    out = result_lines("g1", "m2", stats(with_actual=True))  # pts 31 inside, reb 8 inside, ast 14 above 13.5
    assert "inside" in out["stats"]["pts"].lower() or "landed in it" in out["stats"]["pts"]
    assert "13.5" in out["stats"]["ast"] and "14" in out["stats"]["ast"]
    assert "2 of 3" in out["summary"]


def test_result_lines_below_range_is_called_a_miss():
    st = stats(with_actual=True)
    st["pts"]["actual"] = 20
    text = result_lines("g1", "m2", st)["stats"]["pts"]
    assert "20" in text and ("miss" in text or "wrong" in text or "short" in text)


def test_void_game_gets_no_grade():
    out = result_lines("g1", "m2", {}, void_reason="Luka didn't play")
    assert "luka didn't play" in out["void"].lower() and "stats" not in out
