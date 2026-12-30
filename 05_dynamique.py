"""Dynamique d'un bras à deux axes : équations de Lagrange, vérifiées par la conservation de l'énergie."""
import numpy as np
m1, m2, l1, l2, g = 3., 2., .4, .3, 9.81; c1, c2 = l1 / 2, l2 / 2; I1, I2 = m1 * l1 ** 2 / 12, m2 * l2 ** 2 / 12
def matrices(q, w):
    c, s = np.cos(q[1]), np.sin(q[1]); a = m2 * l1 * c2
    M = np.array([[I1 + I2 + m1 * c1 ** 2 + m2 * (l1 ** 2 + c2 ** 2) + 2 * a * c, I2 + m2 * c2 ** 2 + a * c], [I2 + m2 * c2 ** 2 + a * c, I2 + m2 * c2 ** 2]])
    C = np.array([-a * s * (2 * w[0] * w[1] + w[1] ** 2), a * s * w[0] ** 2]); G = g * np.array([(m1 * c1 + m2 * l1) * np.cos(q[0]) + m2 * c2 * np.cos(q.sum()), m2 * c2 * np.cos(q.sum())]); return M, C, G
def energie(q, w): M, _, _ = matrices(q, w); return .5 * w @ M @ w + g * ((m1 * c1 + m2 * l1) * np.sin(q[0]) + m2 * c2 * np.sin(q.sum()))
def pas(q, w, tau, dt):                                  # Runge-Kutta 4
    f = lambda q, w: (w, np.linalg.solve((A := matrices(q, w))[0], tau - A[1] - A[2]))
    a = f(q, w); b = f(q + dt / 2 * a[0], w + dt / 2 * a[1]); c = f(q + dt / 2 * b[0], w + dt / 2 * b[1]); d = f(q + dt * c[0], w + dt * c[1]); return q + dt / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]), w + dt / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
if __name__ == "__main__":
    q, w = np.array([.5, 1.]), np.zeros(2); E0 = energie(q, w); pire = 0
    for _ in range(5000): q, w = pas(q, w, np.zeros(2), 1e-3); pire = max(pire, abs(energie(q, w) - E0))
    print(f"chute libre pendant 5 s : l'énergie varie de {pire:.1e} J au plus, sur {abs(E0):.1f} J")
    for nom, q in (("tendu à l'horizontale", [0, 0]), ("replié", [0, 2.6]), ("à la verticale", [np.pi / 2, 0])): M, _, G = matrices(np.array(q), np.zeros(2)); print(f"{nom:22s} inertie vue par l'axe 1 : {M[0, 0]:.2f} kg.m², couple pour tenir : {G[0]:5.1f} N.m")
    q, w, a = np.array([0, .5]), np.array([3., -2.]), np.array([5., 5.]); M, C, G = matrices(q, w); print("en mouvement rapide :  inertie", (M @ a).round(1), " Coriolis et centrifuge", C.round(1), " pesanteur", G.round(1), "N.m")
