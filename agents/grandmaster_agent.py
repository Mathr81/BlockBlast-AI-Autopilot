"""
grandmaster_agent.py — Agent « Grand Maître ».

1. Grille = entier 64 bits (bit r*8+c). Tester / poser / effacer une pièce = quelques
   opérations binaires, ce qui permet de chercher ~100x plus de coups qu'avec des listes.
2. Tour courant : tous les ordres et toutes les positions des pièces sont énumérés ; les
   états identiques sont fusionnés et seuls les meilleurs sont gardés entre deux pièces
   (beam large). Les meilleures grilles finales sont évaluées finement.
3. Quand la grille devient risquée, les meilleures grilles finales sont départagées par
   expectimax : on tire des triplets de pièces aléatoires et on cherche le meilleur coup
   pour chacun (mort = très grosse pénalité).

Les poids de WEIGHTS ont été réglés par simulation (tools/benchmark.py, tools/tune.py).
"""
import random
import time

from autopilot.config import AGENT_COMBO_WINDOW
from autopilot.vision import VALID_SHAPES_TUPLES

# ─────────────────────────────────────────────────────────────────────
# POIDS (réglés par tools/tune.py --objective score : points en 300 tours)
# ─────────────────────────────────────────────────────────────────────
WEIGHTS = {
    # Récompenses de chemin (pendant le tour). Le jeu paie chaque effacement en proportion
    # du combo : une streak de N effacements vaut ~N², d'où des termes qui croissent avec le combo.
    "line":          0.92,    # par ligne effacée
    "combo_line":    0.106,   # par ligne effacée x min(combo, COMBO_CAP)
    "combo_break":  20.3,    # combo perdu (fixe)
    "combo_break_lvl": 1.03,  # combo perdu (x min(combo, COMBO_CAP))
    "mslc_end":      1.73,    # combo actif : par pose sans effacer en fin de tour
    "mslc_end_lvl":  0.13,   # idem x min(combo, COMBO_CAP)
    # Main entière (3 pièces) sans effacer avec un combo actif = traitée comme un combo perdu
    # (x ce poids). Le vrai jeu l'a cassé ainsi au tour 588 du 4/12, mais pas aux tours 473
    # et 554 : règle exacte inconnue, voir docs/AGENT_RESEARCH.md.
    "hand_break":    1.0,
    # Prime des gros effacements (le jeu paie 3 lignes x2, 4 lignes x3) : par ligne au-delà
    # de la prime normale x min(combo, COMBO_CAP). 0 = l'agent l'ignore.
    "multi":         0.0,
    # Distribution des pièces supposée (évaluation + expectimax) : "uniform" ou "real"
    # (mesurée sur le vrai jeu, agents/piece_dist.json)
    "dist":      "uniform",
    # Fonction de valeur apprise (agents/value_net.npz, colab/value_net.ipynb), ajoutée aux
    # feuilles : + value x points futurs prédits (millions) - value_death x proba de mort prédite
    "value":         0.0,
    "value_death":   0.0,
    # Évaluation de la grille finale
    "filled":        2.61,   # par case occupée
    "iso":           0.14,    # case vide isolée (seule une 1x1 y entre)
    "trans":         3.94,    # transitions vide/plein (lignes + colonnes, bords = plein)
    "dead":          3.88,    # case vide qu'aucune pièce >= 3 cases ne peut couvrir
    "miss":        142.6,    # probabilité qu'une pièce aléatoire ne rentre nulle part
    "fragile":      20.9,    # somme p(famille) / (1 + nb de positions possibles)
    "fragile_big":  33.1,    # idem, seulement les pièces de 5+ cases (3x3, 1x5, 2x3, U...)
    "regions":       0.29,   # par zone vide séparée au-delà de la première
    "near7":         2.36,    # ligne/colonne à 7/8 (prête à effacer)
    "near6":         1.57,    # ligne/colonne à 6/8
    # Expectimax
    "death":       400.0,    # pénalité si un triplet tiré ne peut pas être joué
    "death_lvl":     0.0,    # + par point de combo : mourir à combo 470 coûte bien plus qu'à 10
    "la_min_filled": 12,     # expectimax seulement si la grille a au moins ce nb de cases pleines
    "la_top":         8,     # nb de fins de tour départagées par expectimax
    "la_samples":    10,     # nb de triplets aléatoires tirés par candidat
    "la_budget_s":  3.0,     # temps max de l'expectimax par tour (secondes)
    # Poses sans effacer qui cassent le combo, telles que l'agent les anticipe
    # (cf. AGENT_COMBO_WINDOW dans autopilot/config.py : marge de sécurité)
    "combo_window": AGENT_COMBO_WINDOW,
}
COMBO_CAP = 60

# Grand Maître v2 : distribution réelle des pièces + poids réglés dans le monde simulé fidèle
# (pièces réelles, aide du jeu 0,86, casse de main 0,75 : docs/AGENT_RESEARCH.md § 10)
WEIGHTS_V2 = dict(WEIGHTS, dist="real")

# Réglages de recherche
BEAM = 300            # états gardés entre deux pièces
TOP_LEAVES = 60       # grilles finales évaluées finement

# ─────────────────────────────────────────────────────────────────────
# BITBOARDS
# ─────────────────────────────────────────────────────────────────────
FULL = (1 << 64) - 1
ROWS = [0xFF << (8 * r) for r in range(8)]
COLS = [sum(1 << (8 * r + c) for r in range(8)) for c in range(8)]
LINES = ROWS + COLS
NOT_COL0 = FULL ^ COLS[0]
NOT_COL7 = FULL ^ COLS[7]
EDGE_COLS = COLS[0] | COLS[7]
EDGE_ROWS = ROWS[0] | ROWS[7]
TOP56 = FULL >> 8


def grid_to_mask(grid):
    m = 0
    for r in range(8):
        for c in range(8):
            if grid[r][c]:
                m |= 1 << (r * 8 + c)
    return m


def mask_to_grid(m):
    return [[(m >> (r * 8 + c)) & 1 for c in range(8)] for r in range(8)]


def _neighbors(x):
    return ((x << 8) & FULL) | (x >> 8) | ((x << 1) & NOT_COL0) | ((x >> 1) & NOT_COL7)


class Piece:
    """Une forme précalculée : positions valides, cases, lignes touchées."""
    __slots__ = ("form", "key", "size", "offsets", "anchors", "placements")

    def __init__(self, form):
        self.form = [list(r) for r in form]
        self.key = tuple(tuple(r) for r in form)
        h, w = len(form), len(form[0])
        self.offsets = [i * 8 + j for i in range(h) for j in range(w) if form[i][j]]
        self.size = len(self.offsets)
        self.anchors = sum(1 << (r * 8 + c) for r in range(9 - h) for c in range(9 - w))
        self.placements = []  # (masque, lignes touchées, r, c)
        for r in range(9 - h):
            for c in range(9 - w):
                m = sum(1 << (r * 8 + c + o) for o in self.offsets)
                lines = tuple(ROWS[r + i] for i in range(h)) + tuple(COLS[c + j] for j in range(w))
                self.placements.append((m, lines, r, c))

    def fit_anchors(self, free):
        """Bitboard des positions où la forme rentre (bit = coin haut-gauche)."""
        v = self.anchors
        for o in self.offsets:
            v &= free >> o
            if not v:
                return 0
        return v

    def coverage(self, free):
        """Cases que la forme peut couvrir dans au moins une position valide."""
        v = self.fit_anchors(free)
        cov = 0
        if v:
            for o in self.offsets:
                cov |= v << o
        return cov


_PIECES = {}


def get_piece(form):
    key = tuple(tuple(int(x) for x in r) for r in form)
    p = _PIECES.get(key)
    if p is None:
        p = _PIECES[key] = Piece(key)
    return p


# ─────────────────────────────────────────────────────────────────────
# DISTRIBUTION DES PIÈCES (familles = formes à rotation/symétrie près)
# ─────────────────────────────────────────────────────────────────────
def _variants(t):
    out = []
    for _ in range(4):
        t = tuple(zip(*t[::-1]))           # rotation 90°
        out.append(t)
        out.append(tuple(r[::-1] for r in t))  # miroir
    return out


def _families(shapes):
    fams = {}
    for s in shapes:
        fams.setdefault(min(_variants(s)), []).append(s)
    return [sorted(v) for _, v in sorted(fams.items())]


FAMILIES = [[get_piece(s) for s in fam] for fam in _families(VALID_SHAPES_TUPLES)]
FAMILY_P = 1.0 / len(FAMILIES)   # hypothèse : familles équiprobables, orientations uniformes
# (>= 3 cases : une case couvrable seulement par 1x1 / dominos est déjà quasi perdue)
COVER_PIECES = sorted((p for fam in FAMILIES for p in fam if p.size >= 3),
                      key=lambda p: p.size)


def sample_piece(rng):
    return rng.choice(rng.choice(FAMILIES))


_FAM_P = {"uniform": [FAMILY_P] * len(FAMILIES)}
_REAL = []


def _real_pieces():
    if not _REAL:
        from agents.piece_dist import RealPieces
        _REAL.append(RealPieces())
    return _REAL[0]


def _fam_p(dist):
    """Probabilité de chaque famille ; les familles presque jamais vues (< 0,5 %) sont
    ignorées par l'évaluation (gain de temps, contribution négligeable)."""
    p = _FAM_P.get(dist)
    if p is None:
        rp = _real_pieces()
        fam_of = {pc.key: i for i, fam in enumerate(FAMILIES) for pc in fam}
        p = [0.0] * len(FAMILIES)
        for pc, x in zip(rp.pieces, rp.p):
            p[fam_of[pc.key]] += x
        p = _FAM_P[dist] = [x if x >= 0.005 else 0.0 for x in p]
    return p


def sample_hand(rng, dist="uniform"):
    if dist == "uniform":
        return [sample_piece(rng) for _ in range(3)]
    return _real_pieces().hand(rng)


# ─────────────────────────────────────────────────────────────────────
# ÉVALUATION
# ─────────────────────────────────────────────────────────────────────
def quick_eval(g, W=WEIGHTS):
    """Évaluation rapide (~3 µs) pour trier les états intermédiaires."""
    free = FULL ^ g
    iso = free & ~_neighbors(free)
    trans = (((g ^ (g >> 1)) & NOT_COL7).bit_count() + (free & EDGE_COLS).bit_count()
             + ((g ^ (g >> 8)) & TOP56).bit_count() + (free & EDGE_ROWS).bit_count())
    return -(W["filled"] * g.bit_count() + W["iso"] * iso.bit_count() + W["trans"] * trans)


def _count_regions(free):
    """Nombre de zones vides connexes (remplissage par dilatation de bitboard)."""
    n = 0
    while free:
        reg = free & -free
        while True:
            grown = (reg | _neighbors(reg)) & free
            if grown == reg:
                break
            reg = grown
        free ^= reg
        n += 1
    return n


def full_eval(g, W=WEIGHTS):
    """Évaluation complète (~60 µs) : quick_eval + mobilité des pièces + cases mortes."""
    free = FULL ^ g
    score = quick_eval(g, W)
    miss = fragile = fragile_big = 0.0
    for fam, fp in zip(FAMILIES, _fam_p(W.get("dist", "uniform"))):
        if not fp:
            continue
        cnt = 0
        for p in fam:
            v = p.fit_anchors(free)
            if v:
                cnt += v.bit_count()
        if not cnt:
            miss += fp
        fragile += fp / (1 + cnt)
        if fam[0].size >= 5:
            fragile_big += fp / (1 + cnt)
    regions = _count_regions(free)
    cov = 0
    for p in COVER_PIECES:
        cov |= p.coverage(free)
        if cov == free:
            break
    dead = (free & ~cov).bit_count()
    near7 = near6 = 0
    for L in LINES:
        k = (g & L).bit_count()
        if k == 7:
            near7 += 1
        elif k == 6:
            near6 += 1
    return (score - W["miss"] * miss - W["fragile"] * fragile - W["dead"] * dead
            - W["fragile_big"] * fragile_big - W["regions"] * max(0, regions - 1)
            + W["near7"] * near7 + W["near6"] * near6)


# ─────────────────────────────────────────────────────────────────────
# RECHERCHE D'UN TOUR
# ─────────────────────────────────────────────────────────────────────
def search_turn(g0, pieces, combo, mslc, W=WEIGHTS, beam=BEAM, top=TOP_LEAVES):
    """
    Énumère les enchaînements des `pieces` sur la grille g0 (tous ordres, toutes positions).
    Retourne (feuilles, nb_posées) ; feuilles = [(valeur, R, chemin, grille, combo, mslc), ...]
    triées par valeur décroissante (les `top` meilleures selon quick_eval, évaluées finement).
    chemin = ((indice_pièce, indice_placement), ...). nb_posées < len(pieces) = fin de partie.
    """
    n = len(pieces)
    win = W["combo_window"]
    w_line, w_cl = W["line"], W["combo_line"]
    w_br, w_brl = W["combo_break"], W["combo_break_lvl"]
    w_mu = W.get("multi", 0.0)
    cap = COMBO_CAP
    level = {(g0, (1 << n) - 1, mslc, combo): (0.0, ())}
    placed = 0

    for depth in range(n):
        nxt = {}
        for (g, rem, ms, cb), (R, path) in level.items():
            seen = set()
            for pi in range(n):
                if not (rem >> pi) & 1:
                    continue
                pc = pieces[pi]
                if pc.key in seen:   # pièces identiques : interchangeables
                    continue
                seen.add(pc.key)
                nrem = rem & ~(1 << pi)
                for k, (m, lines, _, _) in enumerate(pc.placements):
                    if g & m:
                        continue
                    ng = g | m
                    full = 0
                    cleared = 0
                    for L in lines:
                        if ng & L == L:
                            full |= L
                            cleared += 1
                    if cleared:
                        ng &= ~full
                        cb2 = cb + cleared
                        R2 = R + w_line * cleared + (w_cl + w_mu * max(0, cleared - 2)) * cleared * min(cb2, cap)
                        ms2 = 0
                    else:
                        ms2 = ms + 1
                        cb2 = cb
                        R2 = R
                        if cb2 and ms2 >= win:
                            R2 -= w_br + w_brl * min(cb2, cap)
                            cb2 = 0
                    key = (ng, nrem, ms2, cb2)
                    old = nxt.get(key)
                    if old is None or R2 > old[0]:
                        nxt[key] = (R2, path + ((pi, k),))
        if not nxt:
            break
        placed = depth + 1
        if depth < n - 1 and beam and len(nxt) > beam:
            ranked = sorted(nxt.items(), key=lambda kv: kv[1][0] + quick_eval(kv[0][0], W),
                            reverse=True)
            nxt = dict(ranked[:beam])
        level = nxt

    if placed == 0:
        return [], 0
    if placed < n and beam:
        # Le beam a pu écarter la seule suite viable : on refait sans élagage
        return search_turn(g0, pieces, combo, mslc, W, beam=0, top=top)

    w_ms, w_msl = W["mslc_end"], W["mslc_end_lvl"]
    w_hand = W.get("hand_break", 0.0)
    scored = []
    for (g, _, ms, cb), (R, path) in level.items():
        if cb:
            R -= ms * (w_ms + w_msl * min(cb, cap))
            if ms == mslc + n:  # aucune pièce de la main n'a effacé
                R -= w_hand * (w_br + w_brl * min(cb, cap))
        scored.append((R + quick_eval(g, W), R, path, g, cb, ms))
    scored.sort(key=lambda x: x[0], reverse=True)
    leaves = [(R + full_eval(g, W), R, path, g, cb, ms) for _, R, path, g, cb, ms in scored[:top]]
    w_v, w_vd = W.get("value", 0.0), W.get("value_death", 0.0)
    if w_v or w_vd:
        from agents.value_net import get_net
        p_death, fut = get_net()([l[3] for l in leaves], [l[4] for l in leaves], [l[5] for l in leaves])
        leaves = [(v + w_v * float(f) - w_vd * float(d),) + l[1:]
                  for l, v, f, d in zip(leaves, (l[0] for l in leaves), fut, p_death)]
    leaves.sort(key=lambda x: x[0], reverse=True)
    return leaves, placed


class GrandmasterAgent:
    """Agent Grand Maître : bitboards + beam large + expectimax sur les pièces suivantes."""

    def __init__(self, weights=None, lookahead=True, seed=0):
        self.W = dict(WEIGHTS, **(weights or {}))
        self.lookahead = lookahead
        self.seed = seed

    def plan_turn(self, grid, shapes, current_combo=0, mslc_entrant=0):
        """
        grid : 8x8 (liste ou np.ndarray) ; shapes : formes 5x5 (np.ndarray) ou None/vides.
        Retourne [(slot, row, col, forme), ...] dans l'ordre d'exécution ([] si rien ne rentre).
        """
        g0 = grid_to_mask(grid)
        slots, pieces = [], []
        for idx, s in enumerate(shapes):
            form = _trim(s)
            if form:
                slots.append(idx)
                pieces.append(get_piece(form))
        if not pieces:
            return []

        leaves, placed = search_turn(g0, pieces, current_combo, mslc_entrant, self.W)
        if not leaves:
            return []
        path = leaves[0][2]
        if self.lookahead and placed == len(pieces):
            path = self._lookahead(g0, current_combo, mslc_entrant, leaves)
        return [(slots[pi], pieces[pi].placements[k][2], pieces[pi].placements[k][3],
                 pieces[pi].form) for pi, k in path]

    def _lookahead(self, g0, combo, mslc, leaves):
        """Départage les meilleures fins de tour par l'espérance sur des triplets aléatoires."""
        W = self.W
        if max(g0.bit_count(), leaves[0][3].bit_count()) < W["la_min_filled"]:
            return leaves[0][2]
        cands, seen = [], set()
        for leaf in leaves:
            if leaf[3] not in seen:
                seen.add(leaf[3])
                cands.append(leaf)
                if len(cands) == W["la_top"]:
                    break
        if len(cands) == 1:
            return cands[0][2]
        # Mêmes triplets pour tous les candidats (comparaison équitable), tirage reproductible.
        # Un triplet est évalué pour TOUS les candidats avant de passer au suivant : si le
        # budget de temps est dépassé, chaque candidat a vu les mêmes triplets.
        rng = random.Random(hash((g0, combo, mslc, self.seed)))
        totals = [0.0] * len(cands)
        n = 0
        t0 = time.perf_counter()
        for _ in range(W["la_samples"]):
            trio = sample_hand(rng, W.get("dist", "uniform"))
            for i, (_, _, _, g, cb, ms) in enumerate(cands):
                sub, placed = search_turn(g, trio, cb, ms, W, beam=40, top=8)
                totals[i] += sub[0][0] if placed == 3 else -W["death"] - W["death_lvl"] * cb
            n += 1
            if time.perf_counter() - t0 > W["la_budget_s"]:
                break
        best = max(range(len(cands)), key=lambda i: cands[i][1] + totals[i] / n)
        return cands[best][2]


def _trim(s):
    """Forme 5x5 (np.ndarray / liste) -> sous-matrice minimale en listes, ou None."""
    if s is None:
        return None
    rows = [[int(x) for x in r] for r in s]
    nz_r = [i for i, r in enumerate(rows) if any(r)]
    if not nz_r:
        return None
    nz_c = [j for j in range(len(rows[0])) if any(r[j] for r in rows)]
    return [r[nz_c[0]:nz_c[-1] + 1] for r in rows[nz_r[0]:nz_r[-1] + 1]]
