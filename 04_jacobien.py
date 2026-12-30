import numpy as np
from robot import Robot, bras6
np.set_printoptions(precision=3, suppress=True)
b = Robot([(0, 0, .4, 0), (0, 0, .3, 0)])
q = np.radians([30, 45]); J = b.jacobien(q)[:2]; h = 1e-6; N = np.array([(b.direct(q + h * e)[:2, 3] - b.direct(q - h * e)[:2, 3]) / 2 / h for e in np.eye(2)]).T
print("jacobien\n", J, "\nvérifié par différences finies :", np.allclose(J, N, atol=1e-6))
print("vitesse voulue 0,1 m/s vers la droite → axes à", np.degrees(np.linalg.solve(J, [.1, 0])).round(1), "°/s")
print("tenir 2 kg au bout → les moteurs donnent", (J.T @ [0, 2 * 9.81]).round(2), "N.m")
print("\nen approchant du bras tendu")
for c in (90, 30, 10, 2): J = b.jacobien(np.radians([0, c]))[:2]; print(f"  coude à {c:2d}° : déterminant {np.linalg.det(J):.4f}, pour 0,1 m/s vers la base il faut {np.degrees(np.abs(np.linalg.solve(J, [-.1, 0])).max()):6.0f} °/s, conditionnement {np.linalg.cond(J):5.1f}")
R = bras6(); print("\nbras à 6 axes, poignet aligné (q5 = 0) : plus petite valeur singulière", np.linalg.svd(R.jacobien(np.radians([20, 30, -10, 40, 0, -60])))[1][-1].round(6))
