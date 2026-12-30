import numpy as np
def quintique(q0, q1, T): return lambda t: (lambda s: (q0 + (q1 - q0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5), (q1 - q0) / T * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4), (q1 - q0) / T ** 2 * (60 * s - 180 * s ** 2 + 120 * s ** 3)))(np.clip(t / T, 0, 1))
def trapeze(D, v, a):
    ta = v / a
    if D < v * ta: ta = np.sqrt(D / a); v = a * ta
    T = D / v + ta; return T, v, lambda t: a * t * t / 2 if t < ta else v * (t - ta / 2) if t < T - ta else D - a * (T - t) ** 2 / 2
if __name__ == "__main__":
    print("un axe : 90°, vitesse maximale 180 °/s, accélération maximale 600 °/s²")
    T, v, f = trapeze(90, 180, 600); print(f"  trapèze   : {T:.2f} s, pointe {v:.0f} °/s, l'accélération saute de 0 à 600 d'un coup")
    Tq = max(1.875 * 90 / 180, np.sqrt(5.774 * 90 / 600)); print(f"  quintique : {Tq:.2f} s, vitesse et accélération nulles aux deux bouts")
    D, V, A = np.array([90, 30, -120]), np.array([180, 180, 250]), np.array([600, 400, 800]); L = [trapeze(abs(d), v, a)[0] for d, v, a in zip(D, V, A)]; print("trois axes seuls :", np.round(L, 2), "s → synchronisés sur", round(max(L), 2), "s, l'axe le plus lent commande")
    print("\nligne droite ou axes ? bras plan de (0,6 ; 0,1) à (0,1 ; 0,6)")
    def inv(x, y, a=.4, b=.3): c = np.clip((x * x + y * y - a * a - b * b) / 2 / a / b, -1, 1); t = np.arccos(c); return np.array([np.arctan2(y, x) - np.arctan2(b * np.sin(t), a + b * np.cos(t)), t])
    def dir_(q): return np.array([.4 * np.cos(q[0]) + .3 * np.cos(q.sum()), .4 * np.sin(q[0]) + .3 * np.sin(q.sum())])
    P, Q = np.array([.6, .1]), np.array([.1, .6]); qa, qb = inv(*P), inv(*Q); s = np.linspace(0, 1, 201); n = np.array([1, 1]) / 2 ** .5
    print(f"  interpolation des axes : le bout s'écarte de {1000 * max(abs((dir_(qa + (qb - qa) * k) - P) @ n) for k in s):.0f} mm de la droite")
    X = np.array([inv(*(P + (Q - P) * k)) for k in s]); print(f"  interpolation cartésienne : droite exacte, mais l'axe 2 va de {np.degrees(X[:, 1].min()):.0f} à {np.degrees(X[:, 1].max()):.0f}° et revient, avec une pointe de vitesse {np.abs(np.diff(X[:, 0])).max() / np.abs(np.diff(X[:, 0])).mean():.1f} fois la moyenne sur l'axe 1")
