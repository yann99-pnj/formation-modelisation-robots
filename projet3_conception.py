"""Concevoir un bras de préhension : longueurs, moteurs, réducteurs, à partir d'un cahier des charges."""
import numpy as np
from importlib import import_module
t6 = import_module("06_trajectoire")
CHARGE, ZONE, CYCLE = .5, ((.15, .45), (-.05, .35)), .7    # 0,5 kg ; rectangle vertical x, z (m) ; un mouvement en 0,7 s
g = 9.81
def bras(a, b, moteur2):
    """Masses estimées : tube aluminium de 0,9 kg/m, moteur 2 porté par le coude."""
    m1, m2 = .9 * a, .9 * b; return a, b, m1, m2, moteur2
def couples(R, q, w, acc):
    a, b, m1, m2, mm = R; I1, I2 = m1 * a * a / 3 + mm * a * a + (m2 + CHARGE) * a * a, m2 * b * b / 3 + CHARGE * b * b; h = (m2 / 2 + CHARGE) * a * b; c, s = np.cos(q[1]), np.sin(q[1])
    M = np.array([[I1 + I2 + 2 * h * c, I2 + h * c], [I2 + h * c, I2]]); C = np.array([-h * s * (2 * w[0] * w[1] + w[1] ** 2), h * s * w[0] ** 2])
    G2 = (m2 / 2 + CHARGE) * b * g * np.cos(q.sum()); return M @ acc + C + [((m1 / 2 + mm + m2 + CHARGE) * a * g * np.cos(q[0])) + G2, G2]
def inverse(a, b, x, y):
    c = (x * x + y * y - a * a - b * b) / 2 / a / b
    if abs(c) > .985: return None                          # garder une marge avant le bras tendu
    t = -np.arccos(c); return np.array([np.arctan2(y, x) - np.arctan2(b * np.sin(t), a + b * np.cos(t)), t])
r = np.random.default_rng(0); (x0, x1), (y0, y1) = ZONE; COINS = [(x, y) for x in (x0, x1) for y in (y0, y1)]; TRAJ = [(COINS[i], COINS[j]) for i in range(4) for j in range(4) if i != j]
def evaluer(a, b, mm):
    R = bras(a, b, mm); P = [inverse(a, b, x, y) for x in np.linspace(x0, x1, 7) for y in np.linspace(y0, y1, 7)]
    if any(p is None for p in P): return None
    C, W = [], []
    for A, B in TRAJ:
        qa, qb = inverse(a, b, *A), inverse(a, b, *B); f = [t6.quintique(u, v, CYCLE) for u, v in zip(qa, qb)]
        for t in np.linspace(0, CYCLE, 25): s = np.array([k(t) for k in f]); C.append(couples(R, s[:, 0], s[:, 1], s[:, 2])); W.append(s[:, 1])
    C, W = np.array(C), np.array(W); return np.abs(C).max(0), np.sqrt((C ** 2).mean(0)), np.abs(W).max(0)
res = [(a, b, e) for a in np.arange(.2, .46, .02) for b in np.arange(.2, .46, .02) if (e := evaluer(a, b, .35))]
a, b, e = min(res, key=lambda t: t[2][1][0] + t[2][1][1]); pire = max(res, key=lambda t: t[2][1][0] + t[2][1][1])
print(f"{len(res)} couples de longueurs couvrent la zone ; le meilleur : L1 = {a:.2f} m, L2 = {b:.2f} m")
print(f"  couple de pointe {e[0].round(1)} N.m, efficace {e[1].round(1)} N.m, vitesse {(e[2] * 30 / np.pi).round(0)} tr/min ; le pire choix demanderait {pire[2][1].round(1)} N.m efficaces")
MOTEURS = [("petit moteur 30 W", .10, .30, 3000, 5e-6, .28), ("brushless 50 W", .16, .48, 3000, 4e-6, .35), ("brushless 100 W", .32, .96, 3000, 6e-6, .5), ("brushless 200 W", .64, 1.9, 3000, 2.6e-5, .9), ("brushless 400 W", 1.27, 3.8, 3000, 4.2e-5, 1.3)]
for axe in (0, 1):
    for nom, cn, cm, nm, J, masse in MOTEURS:
        bons = [n for n in (10, 20, 30, 50, 80, 100) if e[2][axe] * 30 / np.pi * n < nm and e[1][axe] / n / .8 * 1.3 < cn and e[0][axe] / n / .8 * 1.3 + J * n * 40 < cm]
        if bons: n = bons[0]; print(f"axe {axe + 1} : {nom}, réduction {n} ({masse} kg) : charge {100 * e[1][axe] / n / .8 / cn:.0f} % du couple nominal, {e[2][axe] * 30 / np.pi * n:.0f} tr/min"); break
        print(f"axe {axe + 1} : {nom} refusé")
for m in (.35, .9, 1.3): v = evaluer(a, b, m); print(f"si le moteur du coude pèse {m} kg : axe 1 à {v[1][0]:.1f} N.m efficaces, {v[0][0]:.1f} de pointe")
