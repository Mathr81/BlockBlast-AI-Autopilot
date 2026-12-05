"""
gen_value_data.py — Données pour apprendre une fonction de valeur (entraînement : colab/value_net.ipynb).

Fait jouer grandmaster-v2-fast dans le monde simulé réaliste. Pour chaque fin de tour (après-état) :
grille 64 bits, combo, mslc, points marqués pendant les `horizon` tours suivants, et mort ou non
dans ces `horizon` tours. Les états trop proches de la fin d'une partie non terminée (horizon
incomplet) sont écartés.

Usage :  python tools/gen_value_data.py --games 1500 --procs 11 --out logs/value_data.npz
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import play_game


def _job(a):
    seed, max_turns, horizon, agent = a
    tr = []
    play_game(agent, seed, max_turns, pieces="real", assist=0.86, hand_break=0.75, trace=tr)
    n, died = len(tr), len(tr) < max_turns
    out = []
    for t, (g, cb, ms, pts) in enumerate(tr):
        end = t + horizon
        if end > n - 1 and not died:
            break
        fut = tr[min(end, n - 1)][3] - pts
        out.append((g, cb, ms, fut, int(died and n - 1 - t < horizon)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=5_000_000)  # loin des graines du protocole et du réglage
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--agent", default="grandmaster-v2-fast")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=os.path.join("logs", "value_data.npz"))
    a = ap.parse_args()
    t0 = time.time()
    with Pool(a.procs or os.cpu_count()) as pool:
        rows = [r for game in pool.imap_unordered(
            _job, [(a.seed + i, a.max_turns, a.horizon, a.agent) for i in range(a.games)])
            for r in game]
    g, cb, ms, fut, dead = zip(*rows)
    np.savez_compressed(a.out, grid=np.array(g, dtype=np.uint64), combo=np.array(cb, dtype=np.int32),
                        mslc=np.array(ms, dtype=np.int8), future=np.array(fut, dtype=np.float32),
                        death=np.array(dead, dtype=np.uint8), horizon=a.horizon)
    print(f"{len(rows)} états, {a.games} parties, mort dans l'horizon {np.mean(dead):.1%}, "
          f"points futurs moy {np.mean(fut):,.0f} -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
