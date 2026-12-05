import random

from agents.piece_dist import RealPieces


def test_real_hands_follow_measured_distribution():
    rp = RealPieces()
    rng = random.Random(0)
    hands = [rp.hand(rng) for _ in range(3000)]
    assert all(len(h) == 3 for h in hands)
    repeat = sum(len({p.key for p in h}) < 3 for h in hands) / len(hands)
    assert repeat < 0.08  # vrai jeu : 25/718 = 3,5 % ; tirage indépendant : ~16 %
    small = sum(p.size <= 3 for h in hands for p in h) / (3 * len(hands))
    assert small < 0.02   # pièces de 1 à 3 cases quasi absentes du vrai jeu
