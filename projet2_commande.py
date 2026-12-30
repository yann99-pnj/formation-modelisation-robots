"""Bras à deux axes et charge : PID, puis compensation de pesanteur, puis couple calculé. Même trajectoire pour tous."""
import numpy as np
from importlib import import_module
d = import_module("05_dynamique"); t6 = import_module("06_trajectoire")
A, B, T = np.array([-.5, .3]), np.array([1.2, 1.6]), .6; f = [t6.quintique(a, b, T) for a, b in zip(A, B)]; UMAX = np.array([60., 25.])
def simuler(loi, charge=0., bruit=True, dt=1e-3):
    q, w = A.copy(), np.zeros(2); err, u = [], np.zeros(2); integ = np.zeros(2); r = np.random.default_rng(0); m2, c2, I2 = d.m2, d.c2, d.I2; pic = np.zeros(2)
    for k in range(int(1.2 / dt)):
        ref = np.array([g(k * dt) for g in f]); e, de = ref[:, 0] - q, ref[:, 1] - w
        if k % 2 == 0: integ += e * 2 * dt; u = np.clip(loi(q, w + r.normal(0, .01, 2) * bruit, e, de, ref[:, 2], integ), -UMAX, UMAX)     # calcul à 500 Hz, avec le modèle NOMINAL
        d.m2, d.c2 = m2 + charge, (m2 * c2 + charge * d.l2) / (m2 + charge); d.I2 = I2 + m2 * (d.c2 - c2) ** 2 + charge * (d.l2 - d.c2) ** 2; q, w = d.pas(q, w, u, dt); d.m2, d.c2, d.I2 = m2, c2, I2
        err.append(e); pic = np.maximum(pic, np.abs(u))
    err = np.degrees(np.array(err)); return np.abs(err).max(), np.abs(err[-100:]).mean(), pic
Kp, Kd = np.array([120., 40.]), np.array([12., 4.])
def pd(q, w, e, de, a, i): return Kp * e + Kd * de
def pid(q, w, e, de, a, i): return Kp * e + Kd * de + 300 * i
def grav(q, w, e, de, a, i): return Kp * e + Kd * de + d.matrices(q, w)[2]
def calcule(q, w, e, de, a, i): M, C, G = d.matrices(q, w); return M @ (a + 400 * e + 40 * de) + C + G
print(f"{'erreur en degrés':32s}{'pendant':>9s}{'à la fin':>10s}      avec 1 kg non prévu")
for n, l in (("PD", pd), ("PID", pid), ("PD + pesanteur", grav), ("couple calculé", calcule)): a, b = simuler(l), simuler(l, 1.); print(f"{n:32s}{a[0]:8.2f}{a[1]:10.2f}      {b[0]:6.2f}{b[1]:8.2f}     couples de pointe {a[2].round(0)}")
def informe(q, w, e, de, a, i):                          # la charge a été pesée : on la met dans le modèle
    m2, c2, I2 = d.m2, d.c2, d.I2; d.m2 = m2 + 1; d.c2 = (m2 * c2 + d.l2) / d.m2; d.I2 = I2 + m2 * (d.c2 - c2) ** 2 + (d.l2 - d.c2) ** 2; u = calcule(q, w, e, de, a, i); d.m2, d.c2, d.I2 = m2, c2, I2; return u
b = simuler(informe, 1.); print(f"{'couple calculé, charge pesée':32s}{'':24s}{b[0]:6.2f}{b[1]:8.2f}     couples de pointe {b[2].round(0)}, limites {UMAX}")
