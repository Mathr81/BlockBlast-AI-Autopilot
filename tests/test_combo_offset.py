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
    frozen = _game(0)
    frozen[-1]["score"] = frozen[0]["score"]  # lecture du score figée
    assert combo_offset(frozen) is None


def test_three_line_bonus_is_not_a_drift():
    recs = _game(0)
    # tour 5 : la pose efface 3 lignes d'un coup ; le jeu paie x2 (prime mesurée)
    recs[5]["cleared"] = [3]
    score = recs[0]["score"]
    for r in recs:
        r["score"] = score
        L = r["cleared"][0]
        score += 1 + 80 * L * (r["combo"] + L) * max(1, L - 1)
    assert abs(combo_offset(recs)) < 1e-9


def test_collapse_seen_on_short_window():
    # Le jeu a cassé le combo (drift = -tout le combo) : visible dès 3 tours
    off = combo_offset(_game(-40, turns=4), min_lines=3)
    assert off < -0.75 * 43
