"""
benchmark.py — Fait jouer des agents hors ligne (sans téléphone) et compare leurs résultats.

Les pièces sont tirées au hasard SANS aide (aucune garantie qu'elles rentrent), parmi le
répertoire réel reconnu par la vision : c'est plus dur que le vrai jeu, donc un agent
qui survit ici survit en jeu. Mêmes graines = mêmes pièces pour tous les agents.

Usage :
    python tools/benchmark.py --agent grandmaster --games 24 --max-turns 2000
    python tools/benchmark.py --agent tacticien grandmaster --games 12 --max-turns 300
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from autopilot.config import ANDROID_COMBO_WINDOW
from autopilot.planner import clear_points, plan_entire_turn_sequence, simulate_local_placement
from agents.grandmaster_agent import grid_to_mask, sample_piece, search_turn

_REAL = None


def _hand(rng, pieces):
    """Une main : uniforme (17 familles, scénario dur) ou distribution réelle mesurée."""
    global _REAL
    if pieces == "uniform":
        return [sample_piece(rng) for _ in range(3)]
    if _REAL is None:
        from agents.piece_dist import RealPieces
        _REAL = RealPieces()
    return _REAL.hand(rng)


def make_agent(key, weights=None):
    if key == "grandmaster":
        from agents.grandmaster_agent import GrandmasterAgent
        return GrandmasterAgent(weights=weights), "Grand Maitre"
    if key == "grandmaster-fast":
        from agents.grandmaster_agent import GrandmasterAgent
        return GrandmasterAgent(weights=weights, lookahead=False), "Grand Maitre"
    if key in ("grandmaster-v2", "grandmaster-v2-fast"):
        from agents.grandmaster_agent import WEIGHTS_V2, GrandmasterAgent
        return GrandmasterAgent(weights=dict(WEIGHTS_V2, **(weights or {})),
                                lookahead=key == "grandmaster-v2"), "Grand Maitre"
    if key == "tacticien":
        from agents.master_tactician_agent import MasterTacticianAgent
        return MasterTacticianAgent(sample_size=16), "Tacticien Personnalise"
    if key == "elite":
        from agents.elite_search_agent import EliteSearchAgent
        return EliteSearchAgent(), "Elite DFS"
    raise ValueError(key)


def _to5x5(form):
    s = np.zeros((5, 5), dtype=np.int8)
    for i, row in enumerate(form):
        s[i, :len(row)] = row
    return s


def play_game(agent_key, seed, max_turns, weights=None, true_window=ANDROID_COMBO_WINDOW,
              hand_break=0.0, pieces="uniform", assist=0.0, trace=None):
    """Joue une partie ; vérifie chaque coup avec les règles (indépendamment de l'agent).
    hand_break : probabilité qu'une main entière sans effacer casse le combo (réel ~0,75).
    assist : probabilité que le jeu remplace une main injouable (réel ~0,86).
    Les tirages aléatoires de ces deux règles ont leur propre générateur : sans eux,
    la suite des mains est la même pour tous les agents.
    trace : liste à remplir, un (grille 64 bits, combo, mslc, points du tour) par tour joué."""
    rng = random.Random(seed)
    ev = random.Random(seed * 7919 + 1)
    agent, name = make_agent(agent_key, weights)
    grid = [[0] * 8 for _ in range(8)]
    combo = mslc = turns = lines = max_combo = clear_moves = points = 0
    plan_time = 0.0
    while turns < max_turns:
        trio = _hand(rng, pieces)
        if assist and ev.random() < assist:
            g = grid_to_mask(grid)
            for _ in range(20):
                if search_turn(g, trio, 0, 0, beam=40, top=1)[1] == 3:
                    break
                trio = _hand(ev, pieces)
        shapes = [_to5x5(p.form) for p in trio]
        t0 = time.perf_counter()
        plan = plan_entire_turn_sequence(np.array(grid, dtype=np.int8), shapes, agent, name,
                                         current_combo=combo, mslc_entrant=mslc)
        plan_time += time.perf_counter() - t0
        if len(plan) < 3:
            break  # au moins une pièce ne rentre pas : partie perdue
        used = set()
        hand_cleared = False
        for idx, r, c, form in plan:
            assert idx not in used and [list(x) for x in form] == trio[idx].form, "coup invalide"
            used.add(idx)
            assert all(not (form[i][j] and grid[r + i][c + j])
                       for i in range(len(form)) for j in range(len(form[0]))), "chevauchement"
            grid, cleared = simulate_local_placement(grid, form, r, c)
            points += sum(map(sum, form))
            mslc += 1
            if cleared:
                mslc = 0
                hand_cleared = True
                combo += cleared
                points += clear_points(cleared, combo)
                lines += cleared
                clear_moves += 1
                max_combo = max(max_combo, combo)
            elif combo and mslc >= true_window:
                combo = 0
        if combo and not hand_cleared and ev.random() < hand_break:
            combo = 0  # règle observée parfois sur le téléphone : main entière sans effacer
        turns += 1
        if trace is not None:
            trace.append((grid_to_mask(grid), combo, mslc, points))
    return dict(turns=turns, died=turns < max_turns, lines=lines, max_combo=max_combo, points=points,
                clear_rate=clear_moves / max(1, 3 * turns), plan_time=plan_time / max(1, turns))


def _job(a):
    return play_game(*a)


def run(agent_key, games, max_turns, seed0=1000, weights=None, procs=None,
        true_window=ANDROID_COMBO_WINDOW, hand_break=0.0, pieces="uniform", assist=0.0):
    with Pool(procs or os.cpu_count()) as pool:
        return pool.map(_job, [(agent_key, seed0 + i, max_turns, weights, true_window, hand_break,
                                pieces, assist) for i in range(games)], chunksize=1)


def summarize(key, res):
    t = [r["turns"] for r in res]
    print(f"{key:18s} tours moy={statistics.mean(t):7.1f} med={statistics.median(t):6.0f} "
          f"min={min(t):5d} | morts={sum(r['died'] for r in res)}/{len(res)} | "
          f"lignes/tour={statistics.mean(r['lines'] / max(1, r['turns']) for r in res):.2f} | "
          f"coups qui effacent={100 * statistics.mean(r['clear_rate'] for r in res):.0f}% | "
          f"combo max moy={statistics.mean(r['max_combo'] for r in res):.0f} | "
          f"points moy={statistics.mean(r['points'] for r in res):,.0f} "
          f"med={statistics.median(r['points'] for r in res):,.0f} | "
          f"{1000 * statistics.mean(r['plan_time'] for r in res):.0f} ms/tour")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", nargs="+", default=["grandmaster"])
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--weights", type=json.loads, default=None,
                    help='poids Grand Maitre a surcharger, ex: \'{"miss": 200}\'')
    ap.add_argument("--true-window", type=int, default=ANDROID_COMBO_WINDOW,
                    help="règle du jeu simulé : poses sans effacer qui cassent le combo")
    ap.add_argument("--hand-break", type=float, nargs="?", const=1.0, default=0.0,
                    help="règle du jeu simulé : probabilité qu'une main entière sans effacer casse "
                         "le combo (seul = 1 ; mesuré sur le vrai jeu : 5 fois sur 7, ~0.75)")
    ap.add_argument("--pieces", choices=["uniform", "real"], default="uniform",
                    help="uniform = 17 familles équiprobables (dur) ; real = distribution mesurée")
    ap.add_argument("--assist", type=float, default=0.0,
                    help="probabilité que le jeu remplace une main injouable (mesuré : ~0.86)")
    ap.add_argument("--procs", type=int, default=None,
                    help="processus en parallèle (défaut : nb de cœurs ; baisser si peu de RAM)")
    args = ap.parse_args()
    for key in args.agent:
        t0 = time.time()
        summarize(key, run(key, args.games, args.max_turns, args.seed, args.weights,
                           procs=args.procs, true_window=args.true_window, hand_break=args.hand_break,
                           pieces=args.pieces, assist=args.assist))
        print(f"   ({time.time() - t0:.0f}s)")
