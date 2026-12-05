"""
piece_stats.py — Mesure la distribution réelle des pièces dans logs/turns_*.jsonl.

Écrit agents/piece_dist.json (fréquence de chaque orientation), lu par le simulateur
(benchmark --pieces real). Affiche aussi : répartition par remplissage de la grille,
mains avec une forme répétée, mains injouables réelles vs attendues sans aide.

Usage :  python tools/piece_stats.py [--playable]
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agents.grandmaster_agent import FAMILIES, FULL, get_piece, grid_to_mask, search_turn
from agents.piece_dist import DIST_PATH, RealPieces


def load(pattern=os.path.join(ROOT, "logs", "turns_*.jsonl")):
    return [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f)]


def hand(r):
    return [get_piece(s) for s in r["pieces"] if s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--playable", action="store_true", help="test (lent) : mains injouables")
    args = ap.parse_args()
    recs = load()
    fam_of = {p.key: i for i, f in enumerate(FAMILIES) for p in f}
    oc = collections.Counter(p.key for r in recs for p in hand(r))
    n = sum(oc.values())
    print(f"{len(recs)} tours, {n} pièces")
    for i, fam in enumerate(FAMILIES):
        k = sum(oc[p.key] for p in fam)
        print(f"  famille {i:2d} ({fam[0].size} cases) {k:4d} = {k / n:5.1%} | "
              + " ".join(f"{oc[p.key]}" for p in fam))
    # Dépendance au remplissage (familles), par tranches de cases pleines
    bins = collections.defaultdict(collections.Counter)
    for r in recs:
        f = sum(row.count("1") for row in r["grid"])
        for p in hand(r):
            bins[0 if f < 12 else 1 if f < 24 else 2][fam_of[p.key]] += 1
    tot = {b: sum(c.values()) for b, c in bins.items()}
    fam_n = collections.Counter(fam_of[k] for k in oc.elements())
    chi = sum((bins[b][i] - fam_n[i] * tot[b] / n) ** 2 / (fam_n[i] * tot[b] / n)
              for b in bins for i in fam_n if fam_n[i] >= 20)
    print(f"remplissage <12/12-23/>=24 : {[tot[b] for b in sorted(tot)]} pièces ; "
          f"khi2 familles fréquentes = {chi:.1f} (ddl {2 * (sum(v >= 20 for v in fam_n.values()) - 1)})")
    dups = sum(len({p.key for p in hand(r)}) < len(hand(r)) for r in recs)
    rng = random.Random(0)
    keys, w = list(oc), list(oc.values())
    iid = sum(len(set(rng.choices(keys, w, k=3))) < 3 for _ in range(100_000)) / 100_000
    print(f"mains avec une forme répétée : {dups}/{len(recs)} (tirage indépendant : {iid * len(recs):.0f})")
    with open(DIST_PATH, "w") as fh:
        json.dump({"source": [os.path.basename(f) for f in sorted(glob.glob(os.path.join(ROOT, "logs", "turns_*.jsonl")))],
                   "repeat_rate": round(dups / len(recs), 4),
                   "orientations": [[list(map(list, k)), c] for k, c in oc.most_common()]}, fh)
    print("écrit", DIST_PATH)
    if args.playable:
        sampler = RealPieces()
        real = exp = fits_r = fits_s = m = 0
        for r in recs:
            pcs = hand(r)
            g = grid_to_mask([[int(c) for c in row] for row in r["grid"]])
            if len(pcs) < 3 or g.bit_count() < 20:
                continue
            m += 1
            real += search_turn(g, pcs, 0, 0, beam=0, top=1)[1] < 3
            fits_r += sum(p.fit_anchors(FULL ^ g) != 0 for p in pcs)
            for _ in range(6):
                t = sampler.hand(rng)
                exp += (search_turn(g, t, 0, 0, beam=40, top=1)[1] < 3) / 6
                fits_s += sum(p.fit_anchors(FULL ^ g) != 0 for p in t) / 6
        print(f"{m} tours à >= 20 cases : mains injouables réelles {real}, attendues sans aide "
              f"{exp:.1f} ; pièce qui rentre : réel {fits_r / 3 / m:.3f}, tirage {fits_s / 3 / m:.3f}")


if __name__ == "__main__":
    main()
