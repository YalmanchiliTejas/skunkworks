import torch
from PIL import Image, ImageDraw

from vton3d.garment_diffusion.sample import rank_candidates
from vton3d.garment_diffusion.tokenizer import tokenize_spec


def test_reranking_uses_both_views_and_skips_invalid_candidates():
    # Two coincident copies of an asymmetric triangular panel share one seam.
    # Their mirror images have distinct orthographic front and back silhouettes.
    def prediction(mirror):
        panel = {
            "vertices": [[0, 0], [mirror * 20, 0], [0, 30]],
            "edges": [{"endpoints": [i, (i + 1) % 3]} for i in range(3)],
        }
        encoded = tokenize_spec(
            {
                "pattern": {
                    "panels": {"a": panel, "b": panel},
                    "stitches": [
                        [{"panel": "a", "edge": 0}, {"panel": "b", "edge": 0}]
                    ],
                }
            },
            2,
            3,
        )
        return (
            encoded["edge_tokens"],
            encoded["stitches"].float(),
            encoded["flips"].float(),
        )

    good, wrong = prediction(1), prediction(-1)
    invalid = (torch.zeros_like(good[0]), *good[1:])
    front = Image.new("L", (20, 30))
    ImageDraw.Draw(front).polygon([(0, 29), (19, 29), (0, 0)], fill=255)
    # Give both candidates equal front evidence; the back breaks the tie.
    opaque = Image.new("L", front.size, 255)
    metadata = [dict(seed=i, conditioning="original", cfg_scale=2.0) for i in range(3)]
    _, _, reports, winner = rank_candidates(
        [invalid, wrong, good],
        metadata,
        [opaque, front.transpose(Image.Transpose.FLIP_LEFT_RIGHT)],
    )
    assert winner == 2
    assert reports[0].error and reports[0].combined_iou is None
    assert reports[2].panel_count == 2
    assert abs(reports[2].front_iou - reports[1].front_iou) < 0.02
    assert reports[2].back_iou > 0.9
    assert reports[2].combined_iou > reports[1].combined_iou
