"""
tune.py — Règle les poids de l'agent Grand Maître par simulation (méthode d'entropie croisée).

Chaque génération : on tire POP jeux de poids autour de la moyenne courante, chacun joue
les mêmes parties (mêmes pièces), on garde les meilleurs (survie ou score, en moyenne
géométrique) et on
recentre la distribution sur eux. Les graines changent à chaque génération (pas de
sur-apprentissage d'un jeu de parties).

Usage :  python tools/tune.py --objective score --max-turns 300 --gens 12 --pop 16 --games 48
Les meilleurs poids sont affichés à chaque génération (à recopier dans WEIGHTS).
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark import play_game
from agents.grandmaster_agent import WEIGHTS

TUNED = ["filled", "iso", "trans", "dead", "miss", "fragile", "fragile_big", "regions",
         "near7", "near6", "line"]
COMBO = ["combo_line", "combo_break", "combo_break_lvl", "mslc_end", "mslc_end_lvl", "multi",
         "hand_break"]
POSITIVE = ("filled", "iso", "trans", "dead", "miss", "fragile", "fragile_big", "regions",
            "combo_line", "combo_break", "combo_break_lvl", "mslc_end", "mslc_end_lvl", "multi",
            "hand_break")


def _job(a):
    weights, seed, max_turns, objective, world = a
    res = play_game("grandmaster-fast", seed, max_turns, weights, **world)
    return res["turns"] if objective == "survival" else res["points"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--elite", type=int, default=4)
    ap.add_argument("--games", type=int, default=36)
    ap.add_argument("--max-turns", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--objective", choices=["survival", "score"], default="score",
                    help="survival = tours survécus ; score = points marqués en --max-turns tours")
    ap.add_argument("--procs", type=int, default=None,
                    help="processus en parallèle (défaut : nb de cœurs ; baisser si peu de RAM)")
    ap.add_argument("--fixed", type=json.loads, default={},
                    help='poids imposés, non réglés, ex: {"dist": "real"}')
    ap.add_argument("--pieces", choices=["uniform", "real"], default="uniform")
    ap.add_argument("--assist", type=float, default=0.0)
    ap.add_argument("--hand-break", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=0.5,
                    help="écart initial relatif (0.5 au départ ; plus petit pour reprendre un réglage)")
    ap.add_argument("--start-gen", type=int, default=0,
                    help="reprise : décale les graines pour ne pas rejouer les parties déjà vues")
    args = ap.parse_args()
    world = dict(pieces=args.pieces, assist=args.assist, hand_break=args.hand_break)
    keys = TUNED + COMBO if args.objective == "score" else TUNED

    rng = random.Random(args.seed)
    mu = {k: args.fixed.get(k, WEIGHTS[k]) for k in keys}
    sigma = {k: max(args.sigma * abs(v), args.sigma) for k, v in mu.items()}
    with Pool(args.procs or os.cpu_count()) as pool:
        for gen in range(args.start_gen, args.start_gen + args.gens):
            t0 = time.time()
            seeds = [100_000 * (gen + 1) + i for i in range(args.games)]
            pop = [dict(mu)]  # la moyenne courante sert de référence
            for _ in range(args.pop - 1):
                pop.append({k: mu[k] + sigma[k] * rng.gauss(0, 1) for k in keys})
            for w in pop:  # signes imposés pour les pénalités
                for k in POSITIVE:
                    if k in w:
                        w[k] = max(0.0, w[k])
            jobs = [(dict(args.fixed, **w), s, args.max_turns, args.objective, world)
                    for w in pop for s in seeds]
            turns = pool.map(_job, jobs, chunksize=1)
            # Moyenne géométrique : la durée des parties est très dispersée, une partie
            # chanceuse ne doit pas suffire à classer un jeu de poids en tête
            scores = [math.exp(statistics.mean(math.log(t + 1)
                                               for t in turns[i * args.games:(i + 1) * args.games]))
                      for i in range(len(pop))]
            order = sorted(range(len(pop)), key=lambda i: scores[i], reverse=True)
            elite = [pop[i] for i in order[:args.elite]]
            for k in keys:
                vals = [e[k] for e in elite]
                mu[k] = statistics.mean(vals)
                sigma[k] = 0.6 * sigma[k] + 0.4 * (statistics.pstdev(vals) + 0.05 * abs(mu[k]))
            print(f"gen {gen + 1}: ref={scores[0]:.1f} meilleur={scores[order[0]]:.1f} "
                  f"moy={statistics.mean(scores):.1f} ({time.time() - t0:.0f}s)")
            print("  mu =", {k: round(v, 3) for k, v in mu.items()}, flush=True)


if __name__ == "__main__":
    main()
