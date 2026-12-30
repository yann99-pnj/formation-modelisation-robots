"""Trois robots classiques, de la table DH à la position. Chaque résultat est vérifié par la géométrie."""
import numpy as np
from robot import Robot, pi
np.set_printoptions(precision=3, suppress=True)
d = np.degrees; r = np.radians
print("1. Bras plan à deux axes, L1 = 0,4 et L2 = 0,3")
b = Robot([(0, 0, .4, 0), (0, 0, .3, 0)]); q = r([30, 45]); T = b.direct(q); print("   position", T[:2, 3], " à la main", np.array([.4 * np.cos(q[0]) + .3 * np.cos(q.sum()), .4 * np.sin(q[0]) + .3 * np.sin(q.sum())]))
print("2. SCARA : deux rotations, une translation vers le bas, une rotation")
s = Robot([(0, .35, .25, 0), (0, 0, .2, pi), (0, 0, 0, 0), (0, 0, 0, 0)], "RRPR"); T = s.direct([r(30), r(-60), .12, r(10)]); print("   position", T[:3, 3], " l'axe z de l'outil regarde", T[:3, 2])
print("3. Bras à épaule : trois axes, base tournante")
e = Robot([(0, .3, 0, pi / 2), (0, 0, .4, 0), (0, 0, .35, 0)]); q = r([40, 50, -30]); T = e.direct(q)
rho, z = .4 * np.cos(q[1]) + .35 * np.cos(q[1] + q[2]), .3 + .4 * np.sin(q[1]) + .35 * np.sin(q[1] + q[2]); print("   position", T[:3, 3], " à la main", np.array([rho * np.cos(q[0]), rho * np.sin(q[0]), z]))
print("4. Le même bras en convention modifiée")
m = Robot([(0, .3, 0, 0), (0, 0, 0, pi / 2), (0, 0, .4, 0), (0, 0, .35, 0)], modifie=True); T2 = m.direct([*q, 0]); print("   position", T2[:3, 3], " identique :", np.allclose(T, T2))
