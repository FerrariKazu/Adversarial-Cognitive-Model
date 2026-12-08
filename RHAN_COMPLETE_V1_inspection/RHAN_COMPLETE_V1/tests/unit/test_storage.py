"""Storage abstraction: local atomic copy, cap, key-escape, upload policy, router, HF retry (mock API)."""
from pathlib import Path

import pytest

from rhan.storage import (DatasetRights, HFStore, KaggleOutputStore, LocalStore, StorageCapExceeded, StorageConfig,
                          StorageError, StorageRouter, UploadPolicy, UploadRefused)


def _f(tmp_path, name="a.bin", data=b"hello"):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_local_roundtrip_and_hash(tmp_path):
    s = LocalStore(tmp_path / "store")
    s.put_file(_f(tmp_path), "x/a.bin")
    assert s.exists("x/a.bin") and s.list("x") == ["x/a.bin"]
    out = s.get_file("x/a.bin", tmp_path / "back" / "a.bin")
    assert out.read_bytes() == b"hello"
    s.put_json({"a": 1}, "m.json")
    assert s.get_json("m.json") == {"a": 1}


def test_key_escape_refused(tmp_path):
    s = LocalStore(tmp_path / "store")
    with pytest.raises(StorageError):
        s.put_file(_f(tmp_path), "../evil.bin")


def test_cap_enforced_and_overwrite_accounting(tmp_path):
    s = LocalStore(tmp_path / "store", cap_bytes=100)
    s.put_file(_f(tmp_path, "b", b"x" * 60), "b")
    with pytest.raises(StorageCapExceeded):
        s.put_file(_f(tmp_path, "c", b"x" * 60), "c")
    s.put_file(_f(tmp_path, "b2", b"y" * 90), "b")            # overwrite of same key fits
    assert s.get_bytes("b") == b"y" * 90


def test_kaggle_store_has_default_cap(tmp_path):
    s = KaggleOutputStore(tmp_path / "k")
    assert s.cap_bytes == int(18 * (1 << 30))


def test_raw_images_never_uploaded():
    pol = UploadPolicy.default()
    with pytest.raises(UploadRefused):
        pol.check("raw_images", ["synthetic"])


def test_unreviewed_dataset_blocks_derived_upload():
    pol = UploadPolicy.default()
    pol.check("checkpoint", ["synthetic"])                      # reviewed True
    pol.check("feature_cache", ["co3d"])                       # now reviewed (B-004 resolved): derived uploads allowed
    with pytest.raises(UploadRefused):
        pol.check("feature_cache", ["mvimgnet"])                 # still unreviewed
    ok = UploadPolicy({"mvimgnet": DatasetRights("mvimgnet", "x", True)})
    ok.check("feature_cache", ["mvimgnet"])
    no = UploadPolicy({"mvimgnet": DatasetRights("mvimgnet", "x", False)})
    with pytest.raises(UploadRefused):
        no.check("feature_cache", ["mvimgnet"])
    with pytest.raises(UploadRefused):
        pol.check("not-a-category")


class FakeApi:
    def __init__(self, fail_times=0, msg="429 Too Many Requests, Retry-After: 3"):
        self.files, self.fail, self.msg, self.calls = {}, fail_times, msg, 0
        self.created = []

    def create_repo(self, repo_id, **kw):
        self.created.append(repo_id)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type):
        self.calls += 1
        if self.fail > 0:
            self.fail -= 1
            raise RuntimeError(self.msg)
        self.files[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def list_repo_files(self, repo_id, repo_type):
        return list(self.files)


def test_hf_retries_on_429_with_retry_after(tmp_path):
    sleeps = []
    api = FakeApi(fail_times=2)
    st = HFStore("me/repo", token="t", policy=UploadPolicy.default(), api=api, sleep=sleeps.append)
    st.put_file(_f(tmp_path), "a.bin", "checkpoint", ["synthetic"])
    assert api.files["a.bin"] == b"hello" and sleeps == [3.0, 3.0]


def test_hf_nontransient_error_raises(tmp_path):
    api = FakeApi(fail_times=1, msg="404 repo not found")
    st = HFStore("me/repo", token="t", api=api, sleep=lambda s: None)
    with pytest.raises(StorageError):
        st.put_file(_f(tmp_path), "a.bin", "checkpoint", ["synthetic"])


def test_hf_policy_checked_before_any_network(tmp_path):
    api = FakeApi()
    st = HFStore("me/repo", token="t", api=api)
    with pytest.raises(UploadRefused):
        st.put_file(_f(tmp_path), "f.npy", "feature_cache", ["mvimgnet"])
    assert api.calls == 0 and api.created == []


def test_hf_requires_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    st = HFStore("me/repo", token=None, api=FakeApi())
    with pytest.raises(UploadRefused):
        st.put_file(_f(tmp_path), "a.bin", "checkpoint", ["synthetic"])


def test_router_mirrors_only_configured_categories(tmp_path):
    api = FakeApi()
    cfg = StorageConfig(backend="local", local_root=str(tmp_path / "primary"), mirror_to_hf=True,
                        hf_repos=(("checkpoint", "me/ckpt"),))
    import os
    os.environ["HF_TOKEN"] = "t"
    try:
        r = StorageRouter(cfg, hf_api=api)
        r.put_file(_f(tmp_path), "ck.pt", "checkpoint", ["synthetic"])
        r.put_file(_f(tmp_path, "m.json", b"{}"), "m.json", "metrics", [])
    finally:
        os.environ.pop("HF_TOKEN", None)
    assert "ck.pt" in api.files and "m.json" not in api.files
    assert r.primary.exists("ck.pt") and r.primary.exists("m.json")


def test_router_mirror_refused_for_unreviewed_derived_data_keeps_primary_clean(tmp_path):
    """A refused HF mirror must raise; primary copy must not claim the artifact was safely uploaded."""
    api = FakeApi()
    cfg = StorageConfig(backend="local", local_root=str(tmp_path / "primary"), mirror_to_hf=True,
                        hf_repos=(("feature_cache", "me/feat"),))
    import os
    os.environ["HF_TOKEN"] = "t"
    try:
        r = StorageRouter(cfg, hf_api=api)
        with pytest.raises(UploadRefused):
            r.put_file(_f(tmp_path), "f.npy", "feature_cache", ["mvimgnet"])
    finally:
        os.environ.pop("HF_TOKEN", None)
    assert api.files == {}
    assert not r.primary.exists("f.npy")          # refused before any write: no half-completed state
