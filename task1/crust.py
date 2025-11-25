import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull


def lift(p):
    z = p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1]
    return np.column_stack([p[:, 0], p[:, 1], z])


def delaunay(p):
    h = ConvexHull(lift(p))
    tri = []
    L = lift(p)
    for s in h.simplices:
        i, j, k = s
        if np.cross(L[j] - L[i], L[k] - L[i])[2] < 0:
            tri.append((i, j, k))
    return tri


def cc(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    A = ax * ax + ay * ay
    B = bx * bx + by * by
    C = cx * cx + cy * cy

    ux = A * (by - cy) + B * (cy - ay) + C * (ay - by)
    uy = A * (cx - bx) + B * (ax - cx) + C * (bx - ax)
    return np.array([ux, uy]) / d


def crust(p):
    n = len(p)
    t1 = delaunay(p)
    centers = []

    for i, j, k in t1:
        centers.append(cc(p[i], p[j], p[k]))

    centers = np.vstack(centers)
    allp = np.vstack([p, centers])

    t2 = delaunay(allp)
    E = set()

    for i, j, k in t2:
        for a, b in [(i, j), (j, k), (k, i)]:
            if a < n and b < n:
                if a > b:
                    a, b = b, a
                E.add((a, b))

    return E


def plot_both(p, e):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].scatter(p[:, 0], p[:, 1], s=1, color="black")
    ax[0].set_title("Initial points")
    ax[0].set_aspect("equal")

    ax[1].scatter(p[:, 0], p[:, 1], s=4, color="blue")
    for i, j in e:
        ax[1].plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color="blue", solid_capstyle="round")

    ax[1].set_title("Crust algo res")
    ax[1].set_aspect("equal")

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def main():
    pts = np.loadtxt("points.txt")
    ed = crust(pts)

    with open("edges.txt", "w") as f:
        for i, j in sorted(ed):
            # print(i, j)
            f.write(f"{i} {j}\n")

    plot_both(pts, ed)


if __name__ == "__main__":
    main()
