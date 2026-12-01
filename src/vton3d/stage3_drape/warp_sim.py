"""Warp thin-shell cloth in MHR world meters, independent of warp.sim."""

import math

import numpy as np
import warp as wp

# Shared skin/contact breakaway coefficient estimated on the dancing benchmark.
# The Stage 2 fabric coefficient controls sliding once contact breaks away.
DEFAULT_STATIC_FRICTION = 2.5


@wp.func
def _outward(mesh: wp.uint64, point: wp.vec3, closest: wp.vec3, sign: float, face: int):
    delta = point - closest
    if wp.length(delta) > 1.0e-8:
        return sign * wp.normalize(delta)
    return wp.mesh_eval_face_normal(mesh, face)


@wp.kernel
def _inspect(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    max_dist: float,
    distances: wp.array(dtype=float),
    closest: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = points[i]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist, 2.0, 0.5)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        distances[i] = wp.length(p - c) * q.sign
        closest[i] = c
        normals[i] = _outward(mesh, p, c, q.sign, q.face)
    else:
        distances[i] = max_dist


def inspect_body(points, body_vertices, body_faces, device="cuda"):
    """Return signed distances (negative inside), closest points and outward normals."""
    points = np.asarray(points)
    vertices = np.asarray(body_vertices)
    query_radius = float(
        np.linalg.norm(np.ptp(np.vstack((points, vertices)), axis=0)) + 1
    )
    mesh = wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device=device),
        indices=wp.array(np.asarray(body_faces).ravel(), dtype=wp.int32, device=device),
        support_winding_number=True,
    )
    locations = wp.array(points, dtype=wp.vec3, device=device)
    distances = wp.empty(len(points), dtype=float, device=device)
    closest = wp.empty_like(locations)
    normals = wp.empty_like(locations)
    wp.launch(
        _inspect,
        len(points),
        [mesh.id, locations, query_radius, distances, closest, normals],
        device=device,
    )
    signed = distances.numpy()
    if not np.isfinite(signed).all() or np.any(signed >= query_radius):
        raise ValueError("Warp could not classify every cloth vertex against the body")
    return signed, closest.numpy(), normals.numpy()


def _torso_heading(apose, posed):
    """Horizontal anterior direction from corresponding central torso points."""
    a = np.asarray(apose)
    height = np.ptp(a[:, 1])
    level = (a[:, 1] - a[:, 1].min()) / height
    middle = (level >= 0.43) & (level <= 0.62)
    mid_x = np.median(a[middle, 0])
    trunk = middle & (np.abs(a[:, 0] - mid_x) < 0.10 * height)
    left = trunk & (a[:, 0] < mid_x - 0.025 * height)
    right = trunk & (a[:, 0] > mid_x + 0.025 * height)
    if not np.any(left) or not np.any(right):
        raise ValueError("Cannot locate both sides of the A-pose torso")
    lateral = np.asarray(posed)[right].mean(axis=0) - np.asarray(posed)[left].mean(
        axis=0
    )
    heading = np.cross(lateral, [0.0, 1.0, 0.0])
    if np.linalg.norm(heading) < 1e-8:
        raise ValueError("Cannot recover horizontal heading from the posed torso")
    return heading / np.linalg.norm(heading)


def _accessible_shell(vertices, faces, clearance, forward, device):
    """Offset patches reachable without colliding with another body surface."""
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    tri = vertices[faces]
    area_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(area_normals, 3, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shell = vertices + (clearance + 0.001) * normals
    points = np.vstack((shell, shell[faces].mean(axis=1)))
    distance = inspect_body(points, vertices, faces, device)[0]
    accessible = np.all(distance[: len(shell)][faces] >= clearance, axis=1)
    accessible &= distance[len(shell) :] >= clearance
    if not np.any(accessible):
        raise ValueError("No reachable exterior patches for body contact")
    # The same metric is applied to a trapped cloth point in _project_shell.
    shell = shell + 3.0 * (shell @ forward)[:, None] * forward
    return wp.Mesh(
        points=wp.array(shell, dtype=wp.vec3, device=device),
        indices=wp.array(faces[accessible].ravel(), dtype=int, device=device),
    )


@wp.kernel
def _predict(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    previous: wp.array(dtype=wp.vec3),
    dt: float,
    gravity: float,
    drag: float,
):
    i = wp.tid()
    previous[i] = x[i]
    x[i] += dt * (drag * v[i] + wp.vec3(0.0, -dt * gravity, 0.0))


@wp.kernel
def _membrane(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    faces: wp.array(dtype=wp.vec3i),
    du: wp.array(dtype=wp.vec3),
    dv: wp.array(dtype=wp.vec3),
    alpha: wp.array(dtype=wp.vec2),
    multipliers: wp.array(dtype=wp.vec3),
    start: int,
):
    # Each launch contains triangles with disjoint vertices. The warp, weft
    # and shear XPBD constraints can update positions directly in sequence.
    f = wp.tid() + start
    ids = faces[f]
    ux = du[f]
    vy = dv[f]
    compliance = alpha[f]
    lam = multipliers[f]
    for mode in range(3):
        fu = wp.vec3(0.0)
        fv = wp.vec3(0.0)
        for j in range(3):
            fu += ux[j] * x[ids[j]]
            fv += vy[j] * x[ids[j]]
        c = wp.dot(fu, fv)
        gu = fv
        gv = fu
        softness = compliance[1]
        if mode == 0:
            c = wp.length(fu) - 1.0
            gu = wp.normalize(fu)
            gv = wp.vec3(0.0)
            softness = compliance[0]
        elif mode == 1:
            c = wp.length(fv) - 1.0
            gu = wp.vec3(0.0)
            gv = wp.normalize(fv)
            softness = compliance[0]
        denom = softness
        for j in range(3):
            g = ux[j] * gu + vy[j] * gv
            denom += inv_mass[ids[j]] * wp.dot(g, g)
        step = -(c + softness * lam[mode]) / denom
        lam[mode] += step
        for j in range(3):
            g = ux[j] * gu + vy[j] * gv
            x[ids[j]] += inv_mass[ids[j]] * step * g
    multipliers[f] = lam


@wp.kernel
def _limit_stretch(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    edges: wp.array(dtype=wp.vec2i),
    rest: wp.array(dtype=float),
    start: int,
    relaxation: float,
):
    e = start + wp.tid()
    ids = edges[e]
    delta = x[ids[1]] - x[ids[0]]
    length = wp.length(delta)
    excess = length - 1.35 * rest[e]
    if excess > 0.0:
        correction = (
            relaxation * excess / (length * (inv_mass[ids[0]] + inv_mass[ids[1]]))
        ) * delta
        x[ids[0]] += inv_mass[ids[0]] * correction
        x[ids[1]] -= inv_mass[ids[1]] * correction


@wp.kernel
def _project_shell(
    x: wp.array(dtype=wp.vec3),
    mesh: wp.uint64,
    shell: wp.uint64,
    forward: wp.vec3,
    max_dist: float,
    clearance: float,
):
    i = wp.tid()
    p = x[i]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist, 2.0, 0.5)
    if q.result:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        if q.sign * wp.length(p - closest) < clearance:
            candidate = closest + clearance * _outward(mesh, p, closest, q.sign, q.face)
            check = wp.mesh_query_point_sign_winding_number(
                mesh, candidate, max_dist, 2.0, 0.5
            )
            if check.result:
                foot = wp.mesh_eval_position(mesh, check.face, check.u, check.v)
                if check.sign * wp.length(candidate - foot) < clearance - 0.0002:
                    # Sliding around the pinch preserves the depth of each
                    # chart. Penalize crossing from front to back of the body.
                    query = p + 3.0 * wp.dot(p, forward) * forward
                    patch = wp.mesh_query_point_no_sign(shell, query, max_dist * 4.0)
                    if patch.result:
                        sample = wp.mesh_eval_position(
                            shell, patch.face, patch.u, patch.v
                        )
                        candidate = sample - 0.75 * wp.dot(sample, forward) * forward
            x[i] = candidate


@wp.kernel
def _bend(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    hinges: wp.array(dtype=wp.vec4i),
    coeffs: wp.array(dtype=wp.vec4),
    alpha: wp.array(dtype=float),
    multipliers: wp.array(dtype=wp.vec3),
    start: int,
):
    h = wp.tid() + start
    ids = hinges[h]
    weights = coeffs[h]
    c = wp.vec3(0.0)
    denom = alpha[h]
    for j in range(4):
        c += weights[j] * x[ids[j]]
        denom += inv_mass[ids[j]] * weights[j] * weights[j]
    step = -(c + alpha[h] * multipliers[h]) / denom
    multipliers[h] += step
    for j in range(4):
        x[ids[j]] += inv_mass[ids[j]] * weights[j] * step


def _color_batches(indices, n):
    # A deterministic greedy coloring lets every constraint in one batch run
    # without atomics or racing another update to a shared cloth vertex.
    occupied = [set() for _ in range(n)]
    groups = []
    for i, row in enumerate(indices):
        unavailable = set().union(*(occupied[v] for v in row))
        color = 0
        while color in unavailable:
            color += 1
        if color == len(groups):
            groups.append([])
        groups[color].append(i)
        for v in row:
            occupied[v].add(color)
    sizes = np.array([len(g) for g in groups])
    batches = [(int(o), int(n)) for o, n in zip(np.r_[0, sizes.cumsum()[:-1]], sizes)]
    return np.concatenate(groups), batches


@wp.kernel
def _sew(
    x: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    members: wp.array(dtype=int),
    strength: wp.array(dtype=float),
):
    # Each thread owns a disjoint connected component of stitched boundary vertices.
    group = wp.tid()
    begin = offsets[group]
    end = offsets[group + 1]
    center = wp.vec3(0.0)
    total = float(0.0)  # noqa: UP018 - Warp needs a mutable scalar for the loop
    for k in range(begin, end):
        i = members[k]
        total += mass[i]
        center += mass[i] * x[i]
    center /= total
    for k in range(begin, end):
        i = members[k]
        x[i] = wp.lerp(x[i], center, strength[0])


@wp.kernel
def _place_guides(
    x: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    targets: wp.array(dtype=wp.vec3),
):
    k = wp.tid()
    x[ids[k]] = targets[k]


def _shoulder_vertices(panels):
    # The front/back bodice stitches above the armscyes are the shoulder seams.
    pairs = panels.stitches
    a, b = pairs.T
    bodice = ((panels.labels[a] == "front") & (panels.labels[b] == "back")) | (
        (panels.labels[b] == "front") & (panels.labels[a] == "back")
    )
    torso_y = panels.rest_xy[panels.labels == "front", 1]
    high = panels.rest_xy[a, 1] >= torso_y.max() - 0.1 * np.ptp(torso_y)
    ids = np.unique(pairs[bodice & high])
    if len(ids) == 0:
        raise ValueError("Pose transfer requires a pair of sewn bodice shoulders")
    return ids


@wp.kernel
def _contact(
    x: wp.array(dtype=wp.vec3),
    previous: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    mesh: wp.uint64,
    max_dist: float,
    thickness: float,
    friction: float,
    static_friction: float,
    dt: float,
):
    i = wp.tid()
    p = x[i]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist, 2.0, 0.5)
    velocity = (p - previous[i]) / dt
    if q.result:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        depth = thickness - q.sign * wp.length(p - closest)
        if depth >= 0.0:
            n = _outward(mesh, p, closest, q.sign, q.face)
            # Positional Coulomb friction arrests tangential displacement from
            # prediction *and* XPBD corrections within this timestep.
            displacement = p - previous[i]
            tangent = displacement - wp.dot(displacement, n) * n
            # Breakaway is load-limited: a separated point has no traction.
            # Once sliding, dissipate only the material's kinetic coefficient.
            slip = wp.length(tangent)
            stick = 1.0
            if slip > static_friction * depth:
                stick = wp.min(1.0, friction * depth / wp.max(slip, 1e-8))
            x[i] = closest + thickness * n - stick * tangent
            velocity = (x[i] - previous[i]) / dt
            # An overlap correction is a geometric impulse. Suppress rebound.
            velocity -= wp.max(wp.dot(velocity, n), 0.0) * n
    v[i] = velocity


def _hinges(xy, faces):
    """Flat rest-shape isometric bending stencil on each interior panel edge."""
    opposite = {}
    ids, weights, factors = [], [], []
    for tri in faces:
        for j in range(3):
            a, b = sorted((int(tri[j - 1]), int(tri[j])))
            d = int(tri[(j + 1) % 3])
            if (a, b) not in opposite:
                opposite[a, b] = d
                continue
            c = opposite.pop((a, b))
            edge = xy[b] - xy[a]
            length = np.linalg.norm(edge)
            unit = edge / length
            dc, dd = xy[c] - xy[a], xy[d] - xy[a]
            tc, td = (dc @ unit) / length, (dd @ unit) / length
            normal = np.array([-unit[1], unit[0]])
            hc, hd = abs(dc @ normal), abs(dd @ normal)
            wc, wd = hd / (hc + hd), hc / (hc + hd)
            wb = -(wc * tc + wd * td)
            ids.append((a, b, c, d))
            weights.append((-1 - wb, wb, wc, wd))
            # Curvature energy ~ B * edge length / dual height * dihedral^2.
            lever = wc * hc
            factors.append(length / ((hc + hd) * lever * lever))
    return np.asarray(ids), np.asarray(weights), np.asarray(factors)


def _seam_groups(stitches, count):
    parent = np.arange(count)

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in stitches:
        parent[root(b)] = root(a)
    groups = {}
    for i in np.unique(stitches):
        groups.setdefault(root(i), []).append(i)
    values = list(groups.values())
    return np.cumsum([0] + [len(group) for group in values]), np.concatenate(values)


class _Cloth:
    def __init__(self, panels, initial, material, dt, device):
        self.device = device

        def array(values, kind):
            return wp.array(values, dtype=kind, device=device)

        xy = np.asarray(panels.rest_xy, dtype=np.float64)
        faces = np.asarray(panels.faces)
        # Gradients of triangle shape functions in the flat warp/weft frame.
        basis = np.stack([xy[faces[:, j]] - xy[faces[:, 0]] for j in (1, 2)], axis=1)
        inv = np.linalg.inv(basis)
        area = abs(np.linalg.det(basis)) * 0.5
        gradients = np.concatenate((-inv.sum(axis=2, keepdims=True), inv), axis=2)
        mass = np.zeros(len(xy))
        np.add.at(mass, faces.ravel(), np.repeat(material.density_kg_m2 * area / 3, 3))
        if np.any(mass <= 0):
            raise ValueError("Cloth vertices must have positive tributary area")
        hinges, weights, factors = _hinges(xy, faces)
        tri_order, self.tri_batches = _color_batches(faces, len(xy))
        hinge_order, self.hinge_batches = _color_batches(hinges, len(xy))
        faces = faces[tri_order]
        gradients = gradients[tri_order]
        area = area[tri_order]
        hinges, weights, factors = (
            hinges[hinge_order],
            weights[hinge_order],
            factors[hinge_order],
        )
        seam_offsets, seam_ids = _seam_groups(panels.stitches, len(xy))
        compliance = 1 / (
            dt
            * dt
            * area[:, None]
            * np.array([material.stretch_stiffness, material.shear_stiffness])
        )
        self.x = array(initial, wp.vec3)
        self.v = wp.zeros_like(self.x)
        self.previous = wp.empty_like(self.x)
        self.n = len(xy)
        self.seam_groups = seam_offsets, seam_ids
        self.group_count = len(seam_offsets) - 1
        self.strength = array([1.0], float)
        inv_mass = array(1 / mass, float)
        edges = np.unique(
            np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
        )
        order, self.edge_batches = _color_batches(edges, len(xy))
        edges = edges[order]
        lengths = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
        self.stretch_limit = [
            self.x,
            inv_mass,
            array(edges, wp.vec2i),
            array(lengths, float),
        ]
        self.triangle_lambda = wp.zeros(len(faces), dtype=wp.vec3, device=device)
        self.hinge_lambda = wp.zeros(len(hinges), dtype=wp.vec3, device=device)
        self.membrane = [
            self.x,
            inv_mass,
            array(faces, wp.vec3i),
            array(gradients[:, 0], wp.vec3),
            array(gradients[:, 1], wp.vec3),
            array(compliance, wp.vec2),
            self.triangle_lambda,
        ]
        self.bend = [
            self.x,
            inv_mass,
            array(hinges, wp.vec4i),
            array(weights, wp.vec4),
            array(1 / (factors * material.bend_stiffness * dt * dt), float),
            self.hinge_lambda,
        ]
        self.sew = [
            self.x,
            array(mass, float),
            array(seam_offsets, int),
            array(seam_ids, int),
            self.strength,
        ]

    def project_edges_and_shell(
        self, mesh, shell, forward, max_dist, clearance, sweeps
    ):
        for _ in range(sweeps):
            for start, size in self.edge_batches:
                wp.launch(
                    _limit_stretch,
                    size,
                    [*self.stretch_limit, start, 0.85],
                    device=self.device,
                )
            wp.launch(_sew, self.group_count, self.sew, device=self.device)
            wp.launch(
                _project_shell,
                self.n,
                [self.x, mesh.id, shell.id, forward, max_dist, clearance],
                device=self.device,
            )

    def sweep(self, guides):
        for start, count in self.tri_batches:
            wp.launch(_membrane, count, [*self.membrane, start], device=self.device)
        for start, count in self.hinge_batches:
            wp.launch(_bend, count, [*self.bend, start], device=self.device)
        if guides is not None:
            wp.launch(_place_guides, len(guides[1]), guides, device=self.device)
        wp.launch(_sew, self.group_count, self.sew, device=self.device)


def simulate(
    panels,
    body_apose,
    body_posed,
    body_faces,
    material,
    device="cuda",
    static_friction=DEFAULT_STATIC_FRICTION,
    *, initial_positions=None, shoulder_vertices=None,
):
    """Sew on a static A-pose, transfer once, and relax on a static posed body."""
    from .build_panels import place_panels
    from .transport import transport

    dt = 1 / 180
    # The fabric presets supply the sliding coefficient only. The empirical
    # breakaway coefficient models fabric on skin and can be varied independently.
    if not math.isfinite(static_friction) or static_friction < 0:
        raise ValueError("Static friction must be finite and nonnegative")
    static_friction = max(static_friction, material.friction)
    clearance = max(material.thickness_m, 0.0055)
    steps = {"a": 180, "b": 1, "c": 240}
    sweeps = 5
    device = wp.get_device(device)
    initial = place_panels(panels, body_apose, body_faces) if initial_positions is None else np.asarray(initial_positions)
    if initial.shape != (len(panels.labels), 3) or not np.isfinite(initial).all():
        raise ValueError("Invalid initial garment positions")
    cloth = _Cloth(panels, initial, material, dt, device)
    indices = wp.array(np.asarray(body_faces).ravel(), dtype=int, device=device)

    def collider(vertices):
        return wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device=device),
            indices=indices,
            support_winding_number=True,
        )

    mesh = collider(body_apose)
    forward = np.array([0.0, 0.0, 1.0])
    shell = _accessible_shell(body_apose, body_faces, clearance, forward, device)
    heading = wp.vec3(*forward)
    max_dist = float(np.linalg.norm(np.ptp(body_apose, axis=0)) + 1)
    shoulders = _shoulder_vertices(panels) if shoulder_vertices is None else np.asarray(shoulder_vertices, dtype=int)
    # The distal sleeve bands need pose transport on large arm rotations.
    # Bind them from the collision-free A-pose initialization while dressing
    # the mannequin and release them with the other guides in phase C.
    cuffs = []
    for label in np.unique(panels.labels):
        if label.startswith("sleeve_"):
            ids = np.flatnonzero(panels.labels == label)
            lateral = np.abs(panels.rest_xy[ids, 0])
            cuffs.extend(ids[lateral >= np.quantile(lateral, 0.90)])
    guides = np.unique(np.r_[shoulders, np.array(cuffs, dtype=int)])
    # Hold the sewn shoulder line on the mannequin while the surrounding
    # panels are being joined. Use paired front/back seam midpoints to find
    # the underlying shoulder, independently of clothing thickness or build.
    shoulder_pairs = panels.stitches[np.isin(panels.stitches, shoulders).all(axis=1)]
    shoulder_seed = initial.copy()
    midpoints = initial[shoulder_pairs].mean(axis=1)
    _, closest, normals = inspect_body(midpoints, body_apose, body_faces, device)
    targets = closest + clearance * normals
    shoulder_seed[shoulder_pairs[:, 0]] = targets
    shoulder_seed[shoulder_pairs[:, 1]] = targets
    support = [
        cloth.x,
        wp.array(guides, dtype=int, device=device),
        wp.array(shoulder_seed[guides], dtype=wp.vec3, device=device),
    ]
    drag = math.exp(-material.damping * dt)
    stats = {
        "contact_static_friction": static_friction,
        "contact_kinetic_friction": material.friction,
        "phase_c_duration_sec": steps["c"] * dt,
    }
    for phase, count in steps.items():
        if phase == "b":
            # _Cloth retains its original pattern-based membrane and hinge stencils.
            skin = transport(
                cloth.x.numpy(),
                panels.faces,
                np.char.startswith(panels.labels, "sleeve_"),
                body_apose,
                body_posed,
                body_faces,
                cloth.seam_groups,
            )
            mesh = collider(body_posed)
            forward = _torso_heading(body_apose, body_posed)
            shell = _accessible_shell(
                body_posed, body_faces, clearance, forward, device
            )
            heading = wp.vec3(*forward)
            cloth.x.assign(skin.astype(np.float32))
            # Alternate unilateral rest-edge projection, sewn chart equality
            # and posed-body contact. All corrections precede free dynamics.
            cloth.project_edges_and_shell(mesh, shell, heading, max_dist, clearance, 18)
            cloth.v.zero_()
        for index in range(0 if phase == "b" else count):
            t = (index + 1) / count
            if phase == "a" and index < count // 3:
                # Increase the seam spring projection to its sewn (zero gap) limit.
                ramp = min(1.0, (index + 1) / (count // 3))
                cloth.strength.assign(np.asarray([ramp * ramp], dtype=np.float32))
            gravity = 9.81 * (min(1.0, 3 * t) if phase == "a" else 1)
            wp.launch(
                _predict,
                cloth.n,
                [cloth.x, cloth.v, cloth.previous, dt, gravity, drag],
                device=device,
            )
            cloth.triangle_lambda.zero_()
            cloth.hinge_lambda.zero_()
            for _ in range(sweeps):
                cloth.sweep(None if phase == "c" else support)
            wp.launch(
                _contact,
                cloth.n,
                [
                    cloth.x,
                    cloth.previous,
                    cloth.v,
                    mesh.id,
                    max_dist,
                    clearance,
                    material.friction,
                    static_friction,
                    dt,
                ],
                device=device,
            )
            # Contact can separate the endpoints of a stretched edge, particularly
            # where the arm meets the torso. Alternate these structural and
            # unilateral contact projections before starting the next substep.
            cloth.project_edges_and_shell(mesh, shell, heading, max_dist, clearance, 3)
            # Average the displacements at each sewn material point after friction.
            # The separate chart copies share a position at the next step.
            wp.launch(_sew, cloth.group_count, cloth.sew, device=device)
        vertices = cloth.x.numpy()
        if not np.isfinite(vertices).all():
            raise ValueError(f"Non-finite cloth after phase {phase.upper()}")
        gaps = np.linalg.norm(
            vertices[panels.stitches[:, 0]] - vertices[panels.stitches[:, 1]], axis=1
        )
        stats[f"phase_{phase}_max_seam_gap_m"] = float(gaps.max())
        stats[f"phase_{phase}_substeps"] = count
        if phase == "a" and gaps.max() >= 0.003:
            raise ValueError(
                f"Phase A seam gap {gaps.max():.6f} m exceeds the 3 mm limit"
            )
    return vertices, stats


if __name__ == "__main__":
    from vton3d.stage3_drape.run import main

    main()
