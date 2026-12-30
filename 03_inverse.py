import numpy as np
from robot import Robot, bras6, erreur, pi
np.set_printoptions(precision=1, suppress=True)
def plan2(x, y, a=.4, b=.3):                             # solution exacte, les deux coudes
    c = (x * x + y * y - a * a - b * b) / 2 / a / b
    if abs(c) > 1: return []
    return [np.degrees([np.arctan2(y, x) - np.arctan2(b * np.sin(t), a + b * np.cos(t)), t]) for t in (np.arccos(c), -np.arccos(c))]

def analytique(V):
    """Bras à poignet sphérique : d'abord le centre du poignet (3 premiers axes), ensuite l'orientation (3 derniers)."""
    R, S = bras6(), []; c = V[:3, 3] - .08 * V[:3, 2]; L2, L3 = .455, np.hypot(.035, .42); k = np.arctan2(.42, .035)
    for av in (0, 1):
        q1 = np.arctan2(c[1], c[0]) + av * pi; x = (np.hypot(c[0], c[1]) * (-1 if av else 1)) - .025; z = c[2] - .40; D = (x * x + z * z - L2 ** 2 - L3 ** 2) / 2 / L2 / L3
        if abs(D) > 1: continue
        for t in (np.arccos(D), -np.arccos(D)):
            up = np.arctan2(z, x) - np.arctan2(L3 * np.sin(t), L2 + L3 * np.cos(t)); q2, q3 = pi / 2 - up, -t - k
            W = R.reperes([q1, q2, q3, 0, 0, 0])[3][:3, :3].T @ V[:3, :3]                       # orientation demandée au poignet
            for s in (1, -1):
                q5 = np.arctan2(s * np.hypot(W[0, 2], W[1, 2]), W[2, 2]); sg = 1 if np.sin(q5) >= 0 else -1
                q4, q6 = np.arctan2(-sg * W[1, 2], -sg * W[0, 2]), np.arctan2(-sg * W[2, 1], sg * W[2, 0]); S.append(np.array([q1, q2, q3, q4, q5, q6]))
    S = [(s + pi) % (2 * pi) - pi for s in S]; return [s for s in S if np.linalg.norm(erreur(R.direct(s), V)) < 1e-6]

def numerique(R, V, q, tours=100, lam=.02):              # moindres carrés amortis
    for k in range(tours):
        e = erreur(R.direct(q), V)
        if np.linalg.norm(e) < 1e-8: return q, k
        J = R.jacobien(q); dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * min(1, np.linalg.norm(e)) * np.eye(6), e); q = q + dq * min(1, .5 / np.abs(dq).max())
    return None, tours
if __name__ == "__main__":
    print("bras plan vers (0,5 ; 0,2) :", *plan2(.5, .2)); print("vers (0,8 ; 0) :", plan2(.8, 0), "hors de portée")
    R = bras6(); q = np.radians([20, 30, -10, 40, 50, -60]); V = R.direct(q); S = analytique(V)
    print(f"\nbras à 6 axes : {len(S)} solutions exactes pour la même pose"); [print("  ", np.degrees(s)) for s in S]
    r = np.random.default_rng(0); ok = juste = pas = 0; N = 300; nb = []
    for _ in range(N):
        q = r.uniform(-1, 1, 6) * np.radians([170, 90, 70, 170, 110, 170]); V = R.direct(q); S = analytique(V); nb.append(len(S)); ok += any(np.abs((s - q + pi) % (2 * pi) - pi).max() < 1e-4 for s in S)
        s, k = numerique(R, V, q + r.normal(0, .3, 6)); juste += s is not None; pas += k * (s is not None)
    print(f"\nnombre de solutions selon la pose : de {min(nb)} à {max(nb)}\n{N} poses au hasard : la formule retrouve la bonne solution {ok} fois ; la méthode numérique converge {juste} fois, en {pas / juste:.0f} pas en moyenne")
