from autopilot.planner import combo_offset


def _game(drift, turns=11):
    """Une pièce d'1 case par tour, qui efface 1 ligne ; le jeu compte `drift` de plus que nous."""
    recs, score = [], 1000
    for t in range(turns):
        combo = 40 + t
        recs.append({"turn": t, "score": score, "combo": combo, "mslc": 0,
                     "pieces": [[[1]]], "plan": [[0, 0, 0]], "cleared": [1]})
        score += 1 + 80 * (combo + 1 + drift)
    return recs


def test_offset_matches_drift():
    assert abs(combo_offset(_game(-30)) + 30) < 1e-9
    assert abs(combo_offset(_game(0))) < 1e-9


def test_unusable_windows():
    recs = _game(0)
    assert combo_offset(recs[:5]) is None  # moins de 8 lignes
    recs[3]["all_clear"] = True
    assert combo_offset(recs) is None
