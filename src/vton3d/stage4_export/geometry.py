"""Rigid scene alignment and smooth normals without changing the material mesh."""

import itertools

import numpy as np
import trimesh


def scene_transform(apose, body, garment):
    # The A-pose faces +Z. A rigid fit to corresponding central trunk vertices
    # recovers heading even when the limbs and head rotate independently.
    a, p = np.asarray(apose), np.asarray(body)
    if a.shape != p.shape or not np.isfinite(a).all():
        raise ValueError("A-pose and posed body require corresponding vertices")
    height = np.ptp(a[:, 1])
    level = (a[:, 1] - a[:, 1].min()) / max(height, 1e-9)
    mid_x = np.median(a[(level >= 0.40) & (level <= 0.60), 0])
    trunk = (level >= 0.43) & (level <= 0.62) & (abs(a[:, 0] - mid_x) <= 0.11 * height)
    ref, dst = a[trunk], p[trunk]
    if len(ref) < 4 or np.linalg.matrix_rank(ref - ref.mean(axis=0)) < 3:
        raise ValueError("Not enough noncoplanar torso samples to recover MHR heading")
    u, _, vt = np.linalg.svd((ref - ref.mean(axis=0)).T @ (dst - dst.mean(axis=0)))
    fix = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
    r = vt.T @ fix @ u.T
    forward = r[:, 2]
    yaw = np.arctan2(forward[0], forward[2])
    if np.hypot(forward[0], forward[2]) < 1e-6:
        yaw = np.arctan2(-r[2, 0], r[0, 0])
    matrix = trimesh.transformations.rotation_matrix(-yaw, [0, 1, 0])
    points = np.vstack([p, garment]) @ matrix[:3, :3].T
    lo, hi = points.min(axis=0), points.max(axis=0)
    matrix[:3, 3] = -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    return matrix


def orient_garment(mesh, body):
    """Orient the sewn surface as a whole; preserve panel vertex and UV indexing."""
    vertices, faces = np.asarray(mesh.vertices), mesh.faces.copy()
    # Coincident seam copies remain separate for UVs and strain. Use a welded
    # copy only to propagate winding and average normals across those seams.
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    welded = trimesh.Trimesh(vertices=unique, faces=inverse[faces], process=False)
    # Resolve shared-edge orientation by comparing directed edges. Two incident
    # faces traversing the edge in the same direction need opposite flip flags.
    edges = welded.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys = np.sort(edges, axis=1)
    order = np.lexsort(keys.T)
    neighbors = [[] for _ in range(len(faces))]
    for first, second in itertools.pairwise(order):
        if np.array_equal(keys[first], keys[second]):
            a, b = int(first // 3), int(second // 3)
            reverse = edges[first, 0] == edges[second, 0]
            neighbors[a].append((b, reverse))
            neighbors[b].append((a, reverse))
    signs = np.zeros(len(faces), dtype=np.int8)
    for start in range(len(faces)):
        if signs[start]:
            continue
        stack, component = [start], []
        signs[start] = 1
        while stack:
            i = stack.pop()
            component.append(i)
            for j, reverse in neighbors[i]:
                sign = -signs[i] if reverse else signs[i]
                if not signs[j]:
                    signs[j] = sign
                    stack.append(j)
                elif signs[j] != sign:
                    raise ValueError("Sewn garment has incompatible triangle winding")
        # Cloth is open at its hems. Determine the exterior of each connected
        # sheet by comparison with nearby skin, using evenly sampled faces.
        sample = np.asarray(sorted(component))[:: max(1, len(component) // 128)]
        points = mesh.triangles_center[sample]
        n = mesh.face_normals[sample] * signs[sample, None]
        normals = []
        for chunk in np.array_split(points, max(1, int(np.ceil(len(points) / 16)))):
            nearest = ((chunk[:, None] - body.vertices) ** 2).sum(axis=2).argmin(axis=1)
            normals.extend(body.vertex_normals[nearest])
        if np.sum(np.einsum("ij,ij->i", n, normals) * mesh.area_faces[sample]) < 0:
            signs[component] *= -1
    reverse = signs < 0
    faces[reverse] = faces[reverse, ::-1]
    welded.faces = inverse[faces]
    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=welded.vertex_normals[inverse],
        visual=mesh.visual.copy(),
        process=False,
    )
