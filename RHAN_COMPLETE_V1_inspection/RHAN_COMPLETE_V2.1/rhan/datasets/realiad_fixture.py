"""Fake Real-IAD tree generator for tests and smoke runs."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .realiad import SAMPLE_KEY_RE


def _write_img(path: Path, size: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color=(10, 20, 30)).save(path, format="JPEG")


def _write_mask(path: Path, size: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), color=255).save(path, format="PNG")


def _sk(category, idx, status, defect="HS"):
    if status == "OK":
        return f"{category}_{idx:04d}_OK"
    return f"{category}_{idx:04d}_NG_{defect}"


def _img_rel(category, idx, status, defect, v):
    sk = _sk(category, idx, status, defect)
    if status == "OK":
        return f"{category}/OK/S{idx:04d}/{sk}_C{v}_20230901101234.jpg"
    return f"{category}/NG/{defect}/S{idx:04d}/{sk}_C{v}_20230901101234.jpg"


def _mask_rel(category, idx, defect, v):
    sk = _sk(category, idx, "NG", defect)
    return f"{category}/NG/{defect}/S{idx:04d}/{sk}_C{v}_20230901101234.png"


def make_fake_realiad(
    tmp_dir,
    categories: int = 3,
    samples: int = 4,
    views: int = 3,
    resolution: str = "realiad_1024",
    inject_leakage: bool = False,
    noisy_train: bool = False,
) -> Path:
    root = Path(tmp_dir) / "realiad_root"
    root.mkdir(parents=True, exist_ok=True)
    cat_names = [f"cat{i}" for i in range(categories)]

    for cat in cat_names:
        n_ok = max(1, samples // 2)
        n_ng = max(1, samples - n_ok)
        ok_indices = list(range(1, n_ok + 1))
        ng_indices = list(range(n_ok + 1, n_ok + 1 + n_ng))

        # write images
        for i in ok_indices:
            for v in range(1, views + 1):
                _write_img(root / resolution / _img_rel(cat, i, "OK", "HS", v))
        for i in ng_indices:
            for v in range(1, views + 1):
                _write_img(root / resolution / _img_rel(cat, i, "NG", "HS", v))
                _write_mask(root / resolution / _mask_rel(cat, i, "HS", v))

        meta = {"prefix": resolution, "normal_class": "OK"}

        # train: first OK sample
        train_ok = []
        first_ok = ok_indices[0]
        for v in range(1, views + 1):
            train_ok.append({
                "category": cat,
                "image_path": _img_rel(cat, first_ok, "OK", "HS", v),
                "mask_path": None,
                "anomaly_class": "OK",
            })

        # test OK: rest
        test_ok = []
        for i in ok_indices[1:]:
            for v in range(1, views + 1):
                test_ok.append({
                    "category": cat,
                    "image_path": _img_rel(cat, i, "OK", "HS", v),
                    "mask_path": None,
                    "anomaly_class": "OK",
                })

        # test NG: all ng (standard)
        test_ng = []
        for i in ng_indices:
            for v in range(1, views + 1):
                test_ng.append({
                    "category": cat,
                    "image_path": _img_rel(cat, i, "NG", "HS", v),
                    "mask_path": _mask_rel(cat, i, "HS", v),
                    "anomaly_class": "HS",
                })

        # noisy: move first ng to train-only (remove from test)
        train_ng_noisy = []
        test_ng_standard = list(test_ng)
        if noisy_train:
            first_ng = ng_indices[0]
            for v in range(1, views + 1):
                train_ng_noisy.append({
                    "category": cat,
                    "image_path": _img_rel(cat, first_ng, "NG", "HS", v),
                    "mask_path": _mask_rel(cat, first_ng, "HS", v),
                    "anomaly_class": "HS",
                })
            # remove that sample's views from test
            first_ng_sk = _sk(cat, first_ng, "NG", "HS")
            test_ng_standard = [e for e in test_ng if first_ng_sk not in e["image_path"]]

        # inject leakage: duplicate an NG test entry into train (normal-only violation)
        if inject_leakage:
            if test_ng_standard:
                train_ok = train_ok + [dict(test_ng_standard[0])]

        # write settings
        settings = {
            "realiad_jsons": (list(train_ok), list(test_ok) + list(test_ng_standard), False),
            "realiad_jsons_sv": (list(train_ok[:1]), (list(test_ok) + list(test_ng_standard))[:views], False),
            "realiad_jsons_fuiad_0.0": (list(train_ok), list(test_ok) + list(test_ng_standard), False),
            "realiad_jsons_fuiad_0.1": (list(train_ok) + list(train_ng_noisy), list(test_ok) + list(test_ng_standard), True),
            "realiad_jsons_fuiad_0.2": (list(train_ok) + list(train_ng_noisy), list(test_ok) + list(test_ng_standard), True),
            "realiad_jsons_fuiad_0.4": (list(train_ok) + list(train_ng_noisy), list(test_ok) + list(test_ng_standard), True),
        }

        for sname, (tr, te, noisy) in settings.items():
            jdir = root / sname
            jdir.mkdir(parents=True, exist_ok=True)
            # For noisy variants, ensure NG in train when noisy_train flag OR setting is fuiad non-zero
            train_list = list(tr)
            is_noisy_setting = "fuiad_0." in sname and not sname.endswith("0.0")
            if is_noisy_setting and not noisy_train:
                # still make fuiad non-zero noisy by default (per real protocol)
                if not any(e["anomaly_class"] != "OK" for e in train_list) and ng_indices:
                    first_ng = ng_indices[0]
                    for v in range(1, views + 1):
                        train_list.append({
                            "category": cat,
                            "image_path": _img_rel(cat, first_ng, "NG", "HS", v),
                            "mask_path": _mask_rel(cat, first_ng, "HS", v),
                            "anomaly_class": "HS",
                        })
                    # remove from test to avoid leak
                    fn_sk = _sk(cat, first_ng, "NG", "HS")
                    te = [e for e in te if fn_sk not in e["image_path"]]
            data = {"meta": meta, "train": train_list, "test": list(te)}
            (jdir / f"{cat}.json").write_text(__import__("json").dumps(data), encoding="utf-8")

    return root