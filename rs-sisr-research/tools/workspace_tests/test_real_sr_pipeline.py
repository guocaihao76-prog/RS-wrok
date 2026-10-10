from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r"C:\Users\64867\Desktop\实验结果最新\图片对比_真实遥感局部可视化_MGSFB_20260829")
SCRIPT = Path(r"C:\Users\64867\Documents\rs_work\scripts\evaluate_real_nr_iqa.py")


def load_eval():
    spec = spec_from_file_location("evaluate_real_nr_iqa", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_common_cohort_and_alignment():
    df = pd.read_csv(ROOT / "metrics/common_samples.csv")
    assert len(df) == df.sample_id.nunique() == 27
    for _, row in df.iterrows():
        for col in [c for c in df.columns if c.endswith("_path") and c != "lq_path"]:
            with Image.open(row[col]) as im:
                assert im.mode == "RGB" and im.size == (512, 512)
        with Image.open(row.lq_path) as im:
            assert im.mode == "RGB" and im.size == (128, 128)


def test_bootstrap_reproducible_and_directional():
    module = load_eval()
    values = np.array([1.0, 2.0, 3.0])
    assert module.bootstrap_ci(values, 1000, 20260829) == module.bootstrap_ci(values, 1000, 20260829)
    assert module.bootstrap_ci(values, 1000, 20260829)[0] > 0


def test_selected_crops_map_exactly_to_lr():
    sel = pd.read_csv(ROOT / "figures/selected_crops.csv")
    assert len(sel) == sel.sample_id.nunique() == 6
    for row in sel.itertuples():
        assert row.size == 48 and row.x % 4 == row.y % 4 == 0
        assert 0 <= row.x <= 464 and 0 <= row.y <= 464
        assert (row.x // 4 + row.size // 4) <= 128
        assert (row.y // 4 + row.size // 4) <= 128
