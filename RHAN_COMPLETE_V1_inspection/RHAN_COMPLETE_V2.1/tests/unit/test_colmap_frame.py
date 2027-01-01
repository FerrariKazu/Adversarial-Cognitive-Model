import struct

import numpy as np

from rhan.reconstruction.colmap import read_model, to_viewer_frame


def _write(folder):
    (folder / "cameras.bin").write_bytes(struct.pack("<QiiQQdddd", 1, 1, 1, 64, 48, 50, 50, 32, 24))
    images = struct.pack("<Q", 2)
    for i, x in ((1, -0.5), (2, 0.5)):
        images += struct.pack("<idddddddi", i, 1, 0, 0, 0, x, 0.0, 4.0, 1) + f"{i}.png".encode() + b"\0"
        images += struct.pack("<Q", 1) + struct.pack("<ddq", 1.0, 2.0, 1)
    (folder / "images.bin").write_bytes(images)
    points = struct.pack("<Q", 3)
    for i, p in enumerate(((0, 0, 0), (1, 0, 0), (0, 1, 1))):
        points += struct.pack("<QdddBBBd", i, *p, 10, 20, 30, 0.1) + struct.pack("<Qii", 1, 1, 0)
    (folder / "points3D.bin").write_bytes(points)


def _project(view, points):
    cam = points @ view["R"].T + view["t"]
    pix = cam @ view["K"].T
    return pix[:, :2] / pix[:, 2:]


def test_reads_the_model_and_the_new_frame_keeps_every_pixel(tmp_path):
    _write(tmp_path)
    views, points, colours = read_model(tmp_path)
    assert [v["name"] for v in views] == ["1.png", "2.png"] and colours.tolist()[0] == [10, 20, 30]
    moved, new_points = to_viewer_frame(views, points)
    for before, after in zip(views, moved):
        assert np.allclose(_project(before, points), _project(after, new_points))
        assert -after["R"][1, 1] > 0.99                     # camera up is now +y
