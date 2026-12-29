"""Stable Fast 3D wrapper: input preparation and failing closed. The model itself is not loaded."""
import numpy as np
import pytest

from rhan.hypotheses.generator import ModelUnavailable, StableFast3DBackend
from rhan.hypotheses.sf3d import to_rgba


def test_input_is_cropped_and_transparent_outside_the_object():
    img = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[10:44, 60:77] = True
    out = np.array(to_rgba(img, mask))
    assert out.shape == (40, 40, 4) and (out[:, :, 3] == 255).sum() == 34 * 17


def test_refuses_without_a_mask_or_without_weights(tmp_path):
    with pytest.raises(ValueError):
        to_rgba(np.zeros((8, 8, 3), np.uint8), None)
    with pytest.raises(ModelUnavailable):
        StableFast3DBackend(model_root=tmp_path).generate(np.zeros((8, 8, 3), np.uint8), None)


def test_config_points_at_local_pinned_files(tmp_path):
    backend = StableFast3DBackend(model_root=tmp_path)
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights/config.yaml").write_text(
        'image_tokenizer:\\n  pretrained_model_name_or_path: "facebook/dinov2-large"\\nimage_estimator:\\n  distribution: beta\\n')
    text = (tmp_path / "weights" / backend.pinned_config()).read_text()
    dino, clip = backend.dependencies()
    assert str(dino) in text and f'pretrain: "{clip}"' in text and '"facebook/dinov2-large"' not in text
