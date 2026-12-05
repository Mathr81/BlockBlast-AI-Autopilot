"""
score_fit.py — Vérifie le barème sur les journaux réels (logs/turns_*.jsonl).

1. Régression sur des fenêtres de tours consécutifs (le score affiché défile, un tour isolé
   est trop bruité) : gain lu - cases posées = 80 x somme(b_L x L x combo) + bonus All Clear.
   On estime b_1..b_4 (attendu : 1, 1, 2, 3) et le bonus All Clear (fixe et x combo).
2. Mains entières sans effacer avec un combo actif : le gain des tours suivants dit si le
   jeu a cassé le combo (rapport réel / attendu sans casse proche de 0 = cassé).

Usage :  python tools/score_fit.py [--window 8]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autopilot.planner import simulate_local_placement


def replay(r, c=None, m=None):
    """Poses du tour : [(cases, lignes, combo après, all_clear, mslc après)].
    c, m : combo et mslc d'entrée (défaut : ceux du journal)."""
    g = [[int(x) for x in row] for row in r["grid"]]
    c = r["combo"] if c is None else c
    m = r["mslc"] if m is None else m
    out = []
    for i, row, col in r["plan"]:
        form = r["pieces"][i]
        g, L = simulate_local_placement(g, form, row, col)
        if L:
            c += L
            m = 0
        else:
            m += 1
            if m >= 4:
                c = 0
        out.append((sum(map(sum, form)), L, c, L and not any(map(any, g)), m))
    return out


def games():
    for f in sorted(glob.glob(os.path.join(ROOT, "logs", "turns_*.jsonl"))):
        yield os.path.basename(f), [json.loads(l) for l in open(f)]


def regression(window):
    X, y, ac_turns = [], [], 0
    for _, recs in games():
        for s in range(0, len(recs) - window, window):
            w = recs[s:s + window + 1]
            if (w[0].get("score") is None or w[-1].get("score") is None
                    or any(b["turn"] != a["turn"] + 1 for a, b in zip(w, w[1:]))):
                continue
            row, cells = [0.0] * 6, 0
            for r in w[:-1]:
                for k, L, c, ac, _ in replay(r):
                    cells += k
                    if L:
                        row[min(L, 4) - 1] += 80 * L * c
                    if ac:
                        row[4] += 1
                        row[5] += c
                        ac_turns += 1
            X.append(row)
            y.append(w[-1]["score"] - w[0]["score"] - cells)
    X, y = np.array(X), np.array(y)
    names = ["b1", "b2", "b3", "b4", "AC fixe", "AC x combo"]
    keep = X.any(axis=0)
    coef, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
    pred = X[:, keep] @ coef
    base = X[:, :4] @ np.array([1, 1, 2, 3]) + 0.0
    print(f"{len(y)} fenêtres de {window} tours, {ac_turns} All Clear, "
          f"{(X[:, 2] > 0).sum()} fenêtres avec 3 lignes, {(X[:, 3] > 0).sum()} avec 4")
    for n, v in zip([n for n, k in zip(names, keep) if k], coef):
        print(f"  {n:11s} = {v:10.3f}")
    print(f"  RMS ajusté {np.sqrt(np.mean((y - pred) ** 2)):,.0f} ; barème actuel (1,1,2,3, sans AC) "
          f"{np.sqrt(np.mean((y - base) ** 2)):,.0f} ; points moyens / fenêtre {y.mean():,.0f}")
    # Bonus All Clear seul : résidu du barème actuel dans les fenêtres avec All Clear
    ac = X[:, 4] > 0
    if ac.any():
        for (n, c), res in zip(X[ac][:, 4:6], (y - base)[ac]):
            print(f"  fenêtre avec {n:.0f} All Clear (combo {c:.0f}) : résidu {res:+,.0f}")


def hand_breaks(look=3):
    """Seules les mains dont la pose suivante efface sont informatives : sinon la règle des
    4 poses casse le combo de toute façon."""
    print("Mains entières sans effacer, combo actif, pose suivante qui efface "
          "(gain réel des tours suivants vs combo conservé / cassé) :")
    kept = broke = 0
    for name, recs in games():
        by_turn = {r["turn"]: r for r in recs}
        for r in recs:
            moves = replay(r)
            if len(moves) < 3 or any(mv[1] for mv in moves) or moves[-1][2] == 0:
                continue
            nxt = [by_turn.get(r["turn"] + k) for k in range(1, look + 2)]
            if None in nxt or nxt[0].get("score") is None or nxt[-1].get("score") is None:
                continue
            if not replay(nxt[0], 0, 0)[0][1]:
                continue
            exp, cells = [], 0
            for c, m in ((moves[-1][2], moves[-1][4]), (0, 0)):
                pts = 0
                for x in nxt[:-1]:
                    for k, L, c, _, m in replay(x, c, m):
                        cells += k
                        pts += 80 * L * c * max(1, L - 1) if L else 0
                exp.append(pts)
            real = nxt[-1]["score"] - nxt[0]["score"] - cells // 2
            f = (real - exp[1]) / (exp[0] - exp[1])
            kept += f > 0.5
            broke += f <= 0.5
            print(f"  {name} tour {r['turn']:4d} combo {moves[-1][2]:4d} : réel {real:9,.0f} | "
                  f"si conservé {exp[0]:9,.0f} | si cassé {exp[1]:7,.0f} -> "
                  f"{'CONSERVÉ' if f > 0.5 else 'CASSÉ'} ({f:+.2f})")
    print(f"  bilan : cassé {broke}, conservé {kept}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=8)
    a = ap.parse_args()
    regression(a.window)
    hand_breaks()
