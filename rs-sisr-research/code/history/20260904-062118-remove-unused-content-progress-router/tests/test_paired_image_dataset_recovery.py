import sys
import types

import cv2
import numpy as np
import pytest


# Optional profiling helpers and the CUDA SMM extension are imported by the
# BasicSR package but are not used by dataset recovery tests.
fvcore = types.ModuleType("fvcore")
fvcore_nn = types.ModuleType("fvcore.nn")
fvcore_nn.parameter_count_table = lambda *args, **kwargs: ""
fvcore.nn = fvcore_nn
sys.modules.setdefault("fvcore", fvcore)
sys.modules.setdefault("fvcore.nn", fvcore_nn)

thop = types.ModuleType("thop")
thop.profile = lambda *args, **kwargs: (0, 0)
thop.clever_format = lambda values, *args, **kwargs: values
sys.modules.setdefault("thop", thop)
sys.modules.setdefault("smm_cuda", types.ModuleType("smm_cuda"))

import basicsr.data.paired_image_dataset as dataset_module
from basicsr.data.paired_image_dataset import ImageReadError, PairedImageDataset


class _SequenceFileClient:
    def __init__(self, contents):
        self.contents = iter(contents)
        self.calls = 0

    def get(self, path, client_key):
        self.calls += 1
        return next(self.contents)


def _bare_dataset(**overrides):
    dataset = PairedImageDataset.__new__(PairedImageDataset)
    dataset.io_retry = overrides.get("io_retry", 2)
    dataset.io_retry_sleep = overrides.get("io_retry_sleep", 0)
    dataset.max_skip = overrides.get("max_skip", 2)
    dataset.skip_on_error = overrides.get("skip_on_error", True)
    dataset.paths = overrides.get(
        "paths",
        [
            {"gt_path": "/data/gt/bad.png", "lq_path": "/data/lq/badx4.png"},
            {"gt_path": "/data/gt/good.png", "lq_path": "/data/lq/goodx4.png"},
        ],
    )
    return dataset


def test_decode_retries_the_same_path(monkeypatch):
    dataset = _bare_dataset(io_retry=2)
    dataset.file_client = _SequenceFileClient([b"first", b"second"])
    decoded = iter([None, np.ones((2, 2, 3), dtype=np.float32)])
    monkeypatch.setattr(dataset_module, "imfrombytes", lambda *args, **kwargs: next(decoded))

    image = dataset._imfrombytes_with_retry("/data/gt/image.png", "gt")

    assert image.shape == (2, 2, 3)
    assert dataset.file_client.calls == 2


def test_exhausted_retries_report_the_path(monkeypatch):
    dataset = _bare_dataset(io_retry=2)
    dataset.file_client = _SequenceFileClient([b"broken", b"broken"])
    monkeypatch.setattr(dataset_module, "imfrombytes", lambda *args, **kwargs: None)

    with pytest.raises(ImageReadError, match=r"/data/gt/broken\.png") as error:
        dataset._imfrombytes_with_retry("/data/gt/broken.png", "gt")

    assert "imfrombytes returned None" in str(error.value)
    assert dataset.file_client.calls == 2


def test_training_skips_one_unreadable_pair_with_paths():
    dataset = _bare_dataset(skip_on_error=True, max_skip=2)

    def getitem_once(index):
        if index == 0:
            raise ImageReadError("decode failed")
        return {"selected_index": index}

    dataset._getitem_once = getitem_once

    with pytest.warns(RuntimeWarning) as warning_records:
        sample = dataset[0]

    messages = "\n".join(str(record.message) for record in warning_records)
    assert sample == {"selected_index": 1}
    assert "/data/gt/bad.png" in messages
    assert "/data/lq/badx4.png" in messages
    assert "used index 1" in messages


def test_strict_mode_does_not_skip_read_errors():
    dataset = _bare_dataset(skip_on_error=False)
    dataset._getitem_once = types.MethodType(
        lambda self, index: (_ for _ in ()).throw(ImageReadError("strict failure")),
        dataset,
    )

    with pytest.raises(ImageReadError, match="strict failure"):
        dataset[0]


def test_skip_mode_does_not_hide_non_read_errors():
    dataset = _bare_dataset(skip_on_error=True)
    dataset._getitem_once = types.MethodType(
        lambda self, index: (_ for _ in ()).throw(ValueError("crop mismatch")),
        dataset,
    )

    with pytest.raises(ValueError, match="crop mismatch"):
        dataset[0]


def test_skip_is_bounded_when_all_pairs_are_bad():
    dataset = _bare_dataset(skip_on_error=True, max_skip=1)
    dataset._getitem_once = types.MethodType(
        lambda self, index: (_ for _ in ()).throw(ImageReadError(f"bad index {index}")),
        dataset,
    )

    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="2 candidate pair"):
        dataset[0]


def test_normal_paired_images_keep_the_original_tensor_contract(tmp_path):
    gt_root = tmp_path / "gt"
    lq_root = tmp_path / "lq"
    gt_root.mkdir()
    lq_root.mkdir()
    cv2.imwrite(str(gt_root / "sample.png"), np.full((8, 8, 3), 128, dtype=np.uint8))
    cv2.imwrite(str(lq_root / "sample.png"), np.full((2, 2, 3), 128, dtype=np.uint8))

    dataset = PairedImageDataset({
        "dataroot_gt": str(gt_root),
        "dataroot_lq": str(lq_root),
        "filename_tmpl": "{}",
        "io_backend": {"type": "disk"},
        "phase": "val",
        "scale": 4,
    })

    sample = dataset[0]

    assert sample["gt"].shape == (3, 8, 8)
    assert sample["lq"].shape == (3, 2, 2)
    assert sample["gt_path"].endswith("sample.png")
    assert sample["lq_path"].endswith("sample.png")
