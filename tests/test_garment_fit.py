import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vton3d.schemas import PatternSpec
from vton3d.stage2_garment.extract_pattern import extract
from vton3d.stage2_garment.infer_material import infer
from vton3d.stage2_garment.verify_gate2 import verify
from vton3d.stage3_drape.build_panels import triangulate_panels
from vton3d.stage3_drape.uv_project import project_texture


def photographed_shirt(path, waist=35, sleeve=84, side="front"):
    image = Image.new("RGBA", (220, 180))
    points = [
        (20, 5),
        (40, 10),
        (sleeve, 30),
        (sleeve - 8, 52),
        (48, 43),
        (waist, 95),
        (48, 156),
    ]
    contour = [(110 + x, y) for x, y in points]
    contour += [(110 - x, y) for x, y in points[::-1]]
    ImageDraw.Draw(image).polygon(contour, fill="red" if side == "front" else "blue")
    if side == "back":
        ImageDraw.Draw(image).rectangle((111, 45, 145, 144), fill="lime")
    image.save(path)
    return path


def extract_spec(root, image, **kwargs):
    artifact = extract(root, garment=image, template="t_shirt", **kwargs)
    stage = root / "stage2"
    return artifact, PatternSpec.model_validate_json(
        (stage / artifact.pattern_spec).read_text()
    )


def test_silhouette_changes_cut_and_all_size_coordinates(tmp_path):
    image = photographed_shirt(tmp_path / "shirt.png")
    _, medium = extract_spec(tmp_path / "medium", image, size="M")
    _, large = extract_spec(tmp_path / "large", image, size="XL")
    _, broad = extract_spec(
        tmp_path / "broad", photographed_shirt(tmp_path / "other.png", 51, 65)
    )
    for name, panel in medium.pattern.panels.items():
        np.testing.assert_allclose(
            np.array(panel.vertices) * 1.15,
            large.pattern.panels[name].vertices,
            atol=2e-6,
        )
    a, b = [
        json.loads((tmp_path / n / "stage2/extraction.json").read_text())["fitted_cm"]
        for n in ("medium", "broad")
    ]
    assert a["waist_width"] < b["waist_width"]
    assert a["sleeve_length"] > b["sleeve_length"]
    assert (
        medium.pattern.panels["front"].vertices
        != broad.pattern.panels["front"].vertices
    )
    for pattern in (medium, broad):
        for a, b in pattern.pattern.stitches:

            def length(endpoint, panels=pattern.pattern.panels):
                panel = panels[endpoint.panel]
                i, j = panel.edges[endpoint.edge].endpoints
                return np.linalg.norm(np.subtract(panel.vertices[i], panel.vertices[j]))

            assert length(a) == pytest.approx(length(b), abs=1e-6)
        assert len(triangulate_panels(pattern).faces) > 0


def test_back_atlas_mirrors_real_back_photo_and_removes_stale_back(tmp_path):
    front = photographed_shirt(tmp_path / "front.png")
    back = photographed_shirt(tmp_path / "back.png", side="back")
    artifact, spec = extract_spec(tmp_path, front, garment_back=back)
    mesh = triangulate_panels(spec)
    stage = tmp_path / "stage2"
    atlas, uv = project_texture(
        mesh,
        stage / artifact.garment_rgba,
        back_path=stage / artifact.garment_back_rgba,
    )

    def sample(panel, xy):
        ids = np.flatnonzero(mesh.labels == panel)
        i = ids[np.linalg.norm(mesh.rest_xy[ids] - xy, axis=1).argmin()]
        u, v = uv[i]
        return atlas.getpixel((int(u * atlas.width), int((1 - v) * atlas.height)))

    assert sample("front", [-0.1, -0.35]) == (255, 0, 0)
    assert sample("back", [-0.1, -0.35]) == (0, 255, 0)
    assert sample("back", [0.1, -0.35]) == (0, 0, 255)
    infer(tmp_path, override_fabric="silk_chiffon")
    verify(tmp_path)
    artifact, _ = extract_spec(tmp_path, front)
    assert artifact.garment_back_rgba is None
    assert not (stage / "garment_back_rgba.png").exists()


def test_pbr_and_preupgrade_material_compatibility(tmp_path):
    image = photographed_shirt(tmp_path / "shirt.png")
    extract_spec(tmp_path, image)
    silk = infer(tmp_path, override_fabric="silk_chiffon")
    denim = infer(tmp_path, override_fabric="denim_14oz")
    assert silk.roughness < denim.roughness and silk.bump_strength < denim.bump_strength
    assert denim.metallic == 0 and denim.weave_scale > 0
    path = tmp_path / "stage2/fabric_physics.json"
    legacy = json.loads(path.read_text())
    for field in ("roughness", "metallic", "bump_strength", "weave_scale"):
        legacy.pop(field)
    path.write_text(json.dumps(legacy))
    assert verify(tmp_path)["fabric_family"] == "denim_14oz"


@pytest.mark.parametrize(
    "name", ["t_shirt", "long_sleeve_shirt", "sleeveless_top", "a_line_dress"]
)
def test_template_flat_lay_recovers_bodice_proportions(name):
    from vton3d.stage2_garment.extract_pattern import dimensions, load_pattern
    from vton3d.stage2_garment.silhouette_fit import measure_silhouette

    pattern = load_pattern(name)
    image = Image.new("L", (840, 610))
    px_per_cm = 5
    draw = ImageDraw.Draw(image)
    for label, panel in pattern.pattern.panels.items():
        if label.endswith("front"):
            draw.polygon(
                [(420 + px_per_cm * x, 70 - px_per_cm * y) for x, y in panel.vertices],
                fill=255,
            )
    measured = measure_silhouette(image, pattern)
    width, length = dimensions(pattern)
    assert measured["chest_width"] / px_per_cm == pytest.approx(width, rel=0.06)
    assert measured["torso_length"] / px_per_cm == pytest.approx(length, rel=0.03)
    assert measured["shoulder_width"] / px_per_cm == pytest.approx(
        2 * pattern.pattern.panels["front"].vertices[3][0], rel=0.08
    )
    if "sleeve_right_front" not in pattern.pattern.panels:
        assert measured["sleeve_length"] == 0


@pytest.mark.parametrize(
    "name,offline_flag",
    [
        ("t_shirt", "yes"),
        ("long_sleeve_shirt", "TrUe"),
        ("sleeveless_top", "1"),
        ("a_line_dress", " ON "),
    ],
)
def test_offline_photo_only_and_explicit_overrides(
    tmp_path, monkeypatch, name, offline_flag
):
    from vton3d.stage2_garment.extract_pattern import load_pattern

    monkeypatch.setenv("HF_HUB_OFFLINE", offline_flag)
    for key in ("VLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    image = Image.new("RGBA", (530, 440))
    pattern = load_pattern(name)
    draw = ImageDraw.Draw(image)
    for panel_name, panel in pattern.pattern.panels.items():
        if panel_name.endswith("front"):
            draw.polygon(
                [(256 + 3 * x, 40 - 3 * y) for x, y in panel.vertices],
                fill=(60, 100, 120, 255),
            )
    image.save(tmp_path / "garment.png")
    extract(tmp_path, garment=tmp_path / "garment.png")
    infer(tmp_path)
    assert verify(tmp_path)["template"] == name
    metrics = json.loads((tmp_path / "stage2/metrics.json").read_text())
    assert metrics["extraction"]["pattern_source"] == "offline_silhouette_iou"
    assert (
        metrics["fabric_family"] == "cotton_jersey"
        and metrics["material_source"] == "offline_assumed_cotton_jersey"
    )
    extract(tmp_path, garment=tmp_path / "garment.png", template="sleeveless_top")
    infer(tmp_path, override_fabric="denim_14oz")
    metrics = json.loads((tmp_path / "stage2/metrics.json").read_text())
    assert metrics["extraction"]["pattern_source"] == "template"
    assert (
        metrics["fabric_family"] == "denim_14oz"
        and metrics["material_source"] == "override"
    )


def test_chest_section_excludes_attached_drooping_sleeves():
    from vton3d.stage2_garment.extract_pattern import load_pattern
    from vton3d.stage2_garment.silhouette_fit import measure_silhouette

    mask = Image.new("L", (200, 200))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((52, 10, 147, 189), fill=255)
    draw.polygon([(52, 15), (24, 42), (18, 94), (52, 89)], fill=255)
    draw.polygon([(147, 15), (176, 42), (182, 98), (147, 93)], fill=255)
    widths = measure_silhouette(mask, load_pattern("t_shirt"))
    assert widths["chest_width"] == pytest.approx(95, abs=1)
    assert widths["waist_width"] == 95
    assert widths["hem_width"] == 95


@pytest.mark.parametrize(
    "size,factor", [("XS", 0.88), ("S", 0.94), ("M", 1.0), ("L", 1.07), ("XL", 1.15)]
)
def test_regular_shirt_cut_grade_and_openings(tmp_path, size, factor):
    _, spec = extract_spec(
        tmp_path, photographed_shirt(tmp_path / "shirt.png"), size=size
    )
    front = np.asarray(spec.pattern.panels["front"].vertices) / factor
    sleeve = np.asarray(spec.pattern.panels["sleeve_right_front"].vertices) / factor
    measured = {
        "chest_width": 2 * front[2, 0],
        "waist_width": 2 * front[9, 0],
        "shoulder_width": 2 * front[3, 0],
        "hem_width": 2 * front[1, 0],
        "torso_length": np.ptp(front[:, 1]),
        "sleeve_length": np.linalg.norm(sleeve[2] - sleeve[3]),
        "cuff_circumference": 2 * np.linalg.norm(sleeve[2] - sleeve[1]),
        "armhole_circumference": 2 * np.linalg.norm(front[3] - front[2]),
    }
    bounds = {
        "chest_width": (53, 55),
        "waist_width": (51, 53),
        "shoulder_width": (45, 47),
        "hem_width": (52, 55),
        "torso_length": (68, 72),
        "sleeve_length": (21, 24),
        "cuff_circumference": (36, 38),
        "armhole_circumference": (46, 50),
    }
    reported = json.loads((tmp_path / "stage2/extraction.json").read_text())[
        "fitted_cm"
    ]
    for key, value in measured.items():
        lo, hi = bounds[key]
        assert lo - 2e-6 <= value <= hi + 2e-6, (key, value)
        assert reported[key] == pytest.approx(value * factor, abs=2e-6)
    np.testing.assert_allclose(front[[2, 3]], sleeve[[0, 3]])


def test_crew_opening_uses_both_ends_of_the_upper_notch():
    from vton3d.stage2_garment.keypoints import detect_keypoints

    mask = Image.new("L", (180, 190))
    ImageDraw.Draw(mask).polygon(
        [
            (21, 42),
            (49, 20),
            (70, 12),
            (90, 27),
            (110, 12),
            (131, 20),
            (159, 42),
            (150, 65),
            (132, 55),
            (133, 163),
            (47, 163),
            (48, 55),
            (30, 65),
        ],
        fill=255,
    )
    points = detect_keypoints(mask)
    assert points.neck_left == (70, 12)
    assert points.neck_center == (90, 27)
    assert points.neck_right == (110, 12)
