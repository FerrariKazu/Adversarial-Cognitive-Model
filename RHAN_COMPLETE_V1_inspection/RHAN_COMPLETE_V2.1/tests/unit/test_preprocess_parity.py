import numpy as np
import pytest
from PIL import Image

from rhan.encoders.preprocess import preprocess_image, preprocess_id

T = pytest.importorskip("torchvision.transforms")


@pytest.mark.parametrize("size_wh", [(479, 359), (1054, 1875), (536, 946), (359, 479), (257, 256)])
def test_resize_crop_is_pixel_identical_to_the_stage0a_transform(size_wh):
    pixels = np.random.default_rng(0).integers(0, 256, size=(size_wh[1], size_wh[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    reference = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                           T.ToTensor()])(image).numpy()
    assert np.array_equal(preprocess_image(image, 224, "resize_crop"), reference)


def test_the_corrected_mode_has_a_new_identity():
    assert preprocess_id(224, "resize_crop") == "resize_crop.tv-224-imagenet-norm-bicubic-pil"
    assert preprocess_id(224, "resize_squash") == "resize_squash-224-imagenet-norm-bicubic-pil"
