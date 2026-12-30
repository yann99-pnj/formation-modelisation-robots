"""Un robot série décrit par sa table DH. Toute la formation repose sur ces quelques fonctions."""
import numpy as np

def dh(theta, d, a, alpha):
    """Convention DH classique : Rot(z, θ) · Trans(z, d) · Trans(x, a) · Rot(x, α)."""
    c, s, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])

def dh_modifie(theta, d, a, alpha):
    """Convention modifiée (Craig, Khalil) : Rot(x, α) · Trans(x, a) · Rot(z, θ) · Trans(z, d), avec a et α de l'axe PRÉCÉDENT."""
    c, s, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])

class Robot:
    def __init__(self, table, types=None, outil=None, modifie=False):
        """table : une ligne (θ, d, a, α) par axe. types : 'R' (θ varie) ou 'P' (d varie)."""
        self.t = np.array(table, float); self.n = len(table); self.types = types or "R" * self.n; self.outil = np.eye(4) if outil is None else outil; self.f = dh_modifie if modifie else dh; self.mod = modifie
    def reperes(self, q):
        T, L = np.eye(4), [np.eye(4)]
        for (th, d, a, al), x, typ in zip(self.t, q, self.types): T = T @ (self.f(th + x, d, a, al) if typ == "R" else self.f(th, d + x, a, al)); L.append(T)
        return L
    def direct(self, q): return self.reperes(q)[-1] @ self.outil
    def jacobien(self, q):
        L = self.reperes(q); p = (L[-1] @ self.outil)[:3, 3]; J = np.zeros((6, self.n))
        for i, typ in enumerate(self.types):
            F = L[i + 1] if self.mod else L[i]; z, o = F[:3, 2], F[:3, 3]         # classique : l'axe i tourne autour de z(i-1)
            J[:, i] = np.r_[np.cross(z, p - o), z] if typ == "R" else np.r_[z, 0, 0, 0]
        return J

def erreur(T, V):
    """Écart de position et d'orientation (vecteur rotation) pour aller de T vers V."""
    R = V[:3, :3] @ T[:3, :3].T; w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2; s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    return np.r_[V[:3, 3] - T[:3, 3], w * (np.arctan2(s, c) / s if s > 1e-9 else 1)]

pi = np.pi
def bras6():                                             # un bras à poignet sphérique, dimensions d'un petit robot industriel (m)
    return Robot([(0, .40, .025, -pi / 2), (-pi / 2, 0, .455, 0), (0, 0, .035, -pi / 2), (0, .42, 0, pi / 2), (0, 0, 0, -pi / 2), (0, .08, 0, 0)])
