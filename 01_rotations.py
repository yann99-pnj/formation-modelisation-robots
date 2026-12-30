import numpy as np
np.set_printoptions(precision=3, suppress=True)
def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
r = np.radians
A = Rz(r(90)) @ Rx(r(90)); B = Rx(r(90)) @ Rz(r(90)); v = np.array([1, 0, 0])
print("l'ordre compte : Rz.Rx sur x donne", (A @ v).round(3), ", Rx.Rz donne", (B @ v).round(3))
print("inverse = transposée :", np.allclose(A.T @ A, np.eye(3)), ", déterminant", round(np.linalg.det(A), 6))
def rpy(R): b = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])); return np.degrees([np.arctan2(R[2, 1], R[2, 2]), b, np.arctan2(R[1, 0], R[0, 0])])
R = Rz(r(30)) @ Ry(r(20)) @ Rx(r(10)); print("roulis, tangage, lacet retrouvés :", rpy(R))
P, Q = Rz(r(30)) @ Ry(r(90)) @ Rx(r(10)), Rz(r(50)) @ Ry(r(90)) @ Rx(r(30)); print("blocage de cardan : lacet 30 et roulis 10, ou lacet 50 et roulis 30, donnent la même matrice :", np.allclose(P, Q))
def quat(R): w = np.sqrt(1 + np.trace(R)) / 2; return np.array([w, (R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w])
q = quat(R); print("quaternion (w, x, y, z) :", q, " angle total", round(np.degrees(2 * np.arccos(q[0])), 1), "°")
T = np.eye(4); T[:3, :3], T[:3, 3] = Rz(r(90)), [1, 2, 0]; I = np.eye(4); I[:3, :3], I[:3, 3] = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
print("point (1, 0, 0) du repère B, vu de A :", (T @ [1, 0, 0, 1])[:3], " ; inverse sans calcul matriciel lourd :", np.allclose(I, np.linalg.inv(T)))
