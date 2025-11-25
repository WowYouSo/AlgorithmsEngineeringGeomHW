import numpy as np
from collections import defaultdict, deque


def read_off(path):
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if line.strip() and not line.startswith("#"):
                break
        header = line.strip()

        while True:
            line = f.readline()
            if line.strip() and not line.startswith("#"):
                break
        n_verts, n_faces, *_ = map(int, line.strip().split())

        verts = []
        for _ in range(n_verts):
            line = f.readline()
            while not line.strip():
                line = f.readline()
            x, y, z = map(float, line.strip().split()[:3])
            verts.append((x, y, z))
        verts = np.array(verts)

        faces = []
        for _ in range(n_faces):
            line = f.readline()
            while not line.strip():
                line = f.readline()
            parts = list(map(int, line.strip().split()))
            faces.append(tuple(parts[1:4]))

        return verts, faces


def write_noff(path, verts, normals, faces):
    with open(path, "w") as f:
        f.write("NOFF\n")
        f.write(f"{len(verts)} {len(faces)} 0\n")
        for (x, y, z), (nx, ny, nz) in zip(verts, normals):
            f.write(f"{x} {y} {z} {nx} {ny} {nz}\n")
        for i, j, k in faces:
            f.write(f"3 {i} {j} {k}\n")


def build_manifold_adjacency(faces):
    edge_faces = defaultdict(list)
    for fi, (i, j, k) in enumerate(faces):
        for u, v in [(i, j), (j, k), (k, i)]:
            key = tuple(sorted((u, v)))
            edge_faces[key].append(fi)

    adj = [[] for _ in range(len(faces))]
    for edge, flist in edge_faces.items():
        if len(flist) == 2:
            a, b = flist
            adj[a].append((b, edge))
            adj[b].append((a, edge))
    return adj


def edge_direction(face, edge):
    i, j, k = face
    if (i, j) == edge or (j, k) == edge or (k, i) == edge:
        return 1
    if (j, i) == edge or (k, j) == edge or (i, k) == edge:
        return -1
    return 0


def orient_faces_consistently(faces):
    adj = build_manifold_adjacency(faces)
    n = len(faces)
    visited = [False] * n
    faces = [list(f) for f in faces]

    for start in range(n):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        while queue:
            f = queue.popleft()
            for g, edge in adj[f]:
                if visited[g]:
                    continue
                df = edge_direction(faces[f], edge)
                dg = edge_direction(faces[g], edge)
                if df != 0 and dg != 0 and df == dg:
                    i, j, k = faces[g]
                    faces[g] = [i, k, j]
                visited[g] = True
                queue.append(g)
    return faces


def compute_connected_components(adj):
    n = len(adj)
    comp_id = [-1] * n
    comp = 0
    for i in range(n):
        if comp_id[i] != -1:
            continue
        queue = deque([i])
        comp_id[i] = comp
        while queue:
            f = queue.popleft()
            for g, _ in adj[f]:
                if comp_id[g] == -1:
                    comp_id[g] = comp
                    queue.append(g)
        comp += 1
    return comp_id, comp


def signed_volume(verts, faces):
    vol = 0.0
    for i, j, k in faces:
        v0, v1, v2 = verts[i], verts[j], verts[k]
        vol += np.dot(np.cross(v0, v1), v2)
    return vol / 6.0


def orient_components_outward(verts, faces):
    adj = build_manifold_adjacency(faces)
    comp_id, num = compute_connected_components(adj)

    comps = [[] for _ in range(num)]
    for fi, cid in enumerate(comp_id):
        comps[cid].append(fi)

    for c in comps:
        if not c:
            continue
        f_sub = [faces[i] for i in c]
        vol = signed_volume(verts, f_sub)
        if vol < 0:
            for i in c:
                a, b, c_ = faces[i]
                faces[i] = [a, c_, b]
    return faces


def compute_vertex_normals(verts, faces):
    normals = np.zeros_like(verts)
    for i, j, k in faces:
        p0, p1, p2 = verts[i], verts[j], verts[k]
        n = np.cross(p1 - p0, p2 - p0)
        normals[i] += n
        normals[j] += n
        normals[k] += n
    norms = np.linalg.norm(normals, axis=1)
    normals[norms > 0] /= norms[norms > 0][:, None]
    return normals


def main():
    verts, faces = read_off("inp.off")
    faces = orient_faces_consistently(faces)
    faces = orient_components_outward(verts, faces)
    normals = compute_vertex_normals(verts, faces)
    write_noff("res.off", verts, normals, faces)


if __name__ == "__main__":
    main()
