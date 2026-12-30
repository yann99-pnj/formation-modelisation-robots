"""Un bras à 6 axes suit un cordon : droite, coin arrondi, droite, torche inclinée. Tout est vérifié avant de lancer."""
import numpy as np
from importlib import import_module
from robot import bras6, erreur, pi
inv = import_module("03_inverse"); R = bras6()
LIM = np.radians([[-170, 170], [-100, 135], [-120, 150], [-190, 190], [-120, 120], [-360, 360]]); VMAX = np.radians([360, 330, 360, 380, 380, 600])

def cordon(v=.02, dt=.01, r=.03):
    """Positions tous les 10 ms à vitesse constante : 15 cm, un arc de rayon r, 15 cm."""
    L = [.15, r * pi / 2, .15]; P = []
    for s in np.arange(0, sum(L), v * dt):
        if s < L[0]: p, t = (s, 0), 0.
        elif s < L[0] + L[1]: a = (s - L[0]) / r; p, t = (L[0] + r * np.sin(a), r * (1 - np.cos(a))), a
        else: p, t = (L[0] + r, r + s - L[0] - L[1]), pi / 2
        P.append((*p, t))
    return np.array(P)
def pose(x, y, cap, origine, incl=np.radians(20)):       # torche vers le bas, inclinée de 20° vers l'arrière
    z = np.array([np.sin(incl) * np.cos(cap), np.sin(incl) * np.sin(cap), -np.cos(incl)]); yv = np.array([-np.sin(cap), np.cos(cap), 0]); T = np.eye(4); T[:3, :3] = np.c_[np.cross(yv, z), yv, z]; T[:3, 3] = np.array(origine) + [x, y, 0]; return T

def planifier(origine, v=.02):
    """Garder la même configuration tout du long : on suit la solution la plus proche de la précédente."""
    chemin = cordon(v); meilleurs = []
    for depart in inv.analytique(pose(*chemin[0], origine)):
        q, Q = depart, [depart]; ok = True
        for c in chemin[1:]:
            S = inv.analytique(pose(*c, origine))
            if not S: ok = False; break
            S = [s + 2 * pi * np.round((q - s) / 2 / pi) for s in S]; n = min(S, key=lambda s: np.abs(s - q).max())
            if np.abs(n - q).max() > .15: ok = False; break
            q = n; Q.append(q)
        if not ok: continue
        Q = np.array(Q); V = np.abs(np.diff(Q, axis=0)).max(0) / .01; dans = ((Q > LIM[:, 0]) & (Q < LIM[:, 1])).all(); sing = min(np.linalg.svd(R.jacobien(x))[1][-1] for x in Q[::25]); meilleurs.append((dans and (V < VMAX).all(), sing, (V / VMAX).max(), Q, dans))
    return sorted(meilleurs, key=lambda m: (m[0], m[1]), reverse=True)

if __name__ == "__main__":
    for nom, o in [(f"pièce à {100 * x:.0f} cm de la base", (x, -.10, .15)) for x in (.12, .25, .40, .60, .80)]:
        M = planifier(o); print(f"{nom} : {len(M)} configuration(s) continue(s), {sum(m[0] for m in M)} dans les butées et les vitesses")
        for b, s, v, Q, d in M[:3:2]: print(f"   {'OK ' if b else 'NON'} marge de singularité {s:.3f}, vitesse au pire {100 * v:.0f} % du maximum{'' if d else ', butée dépassée'}")
        if M and M[0][0]:
            Q = M[0][3]; ch = cordon(); e = [np.linalg.norm((R.direct((a + b) / 2)[:3, 3] - (R.direct(a)[:3, 3] + R.direct(b)[:3, 3]) / 2)) for a, b in zip(Q[:-1:20], Q[1::20])]; print(f"   écart entre deux points, si les axes s'interpolent seuls : {1e6 * max(e):.1f} µm ; durée {len(ch) * .01:.1f} s")
