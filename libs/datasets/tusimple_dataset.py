"""TuSimple dataset (label json files + CLRNet-style seg_label masks)."""
import json
from pathlib import Path

import cv2
import numpy as np
from mmdet.datasets.builder import DATASETS
from mmdet.utils import get_root_logger
from tqdm import tqdm

from libs.datasets.culane_dataset import CulaneDataset
from libs.datasets.metrics.tusimple_metric import eval_predictions
from libs.datasets.pipelines import Compose


@DATASETS.register_module
class TuSimpleDataset(CulaneDataset):
    """
    Args:
        data_root (str): Folder the label files' `raw_file` paths are relative to
            (e.g. dataset/tusimple/train_set or dataset/tusimple/test_set).
        data_list (str | List[str]): TuSimple label json file(s), one object per line.
        pipeline (List[dict]): Data transformation pipeline configs.
        test_mode (bool): Test flag (no labels / masks are loaded).
        seg_root (str | None): Folder of the seg_label masks. A mask path is
            `<seg_root>/<raw_file without the leading clips/>` with .png suffix.
    """

    def __init__(self, data_root, data_list, pipeline, test_mode=True, seg_root=None):
        self.img_prefix = data_root
        self.test_mode = test_mode
        self.ori_w, self.ori_h = 1280, 720
        self.diffs = []
        self.seg_root = seg_root
        self.label_files = [data_list] if isinstance(data_list, str) else list(data_list)
        self.samples = [
            json.loads(line) for f in self.label_files for line in open(f) if line.strip()
        ]
        self.img_infos = [s["raw_file"] for s in self.samples]
        self.mask_paths = [self._mask_path(r) for r in self.img_infos]
        print(len(self.img_infos), "data are loaded")
        if not self.test_mode:
            self._set_group_flag()
        self.pipeline = Compose(pipeline)

    def _mask_path(self, raw_file):
        if self.seg_root is None:
            return None
        rel = Path(raw_file)
        rel = rel.relative_to("clips") if rel.parts[0] == "clips" else rel
        return str(Path(self.seg_root) / rel.with_suffix(".png"))

    def load_mask(self, idx):
        # seg_label pngs are 3-channel with identical channels; lane slots 1..6, 0 = background.
        return cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

    def load_labels(self, idx):
        """Lanes as flat [x0, y0, x1, y1, ...] lists, bottom-to-top (y descending)."""
        sample = self.samples[idx]
        ys = sample["h_samples"]
        shapes = []
        for xs in sample["lanes"]:
            pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x >= 0]
            pts.sort(key=lambda p: -p[1])
            if len(pts) > 1:
                shapes.append([v for p in pts for v in p])
        return shapes, [1] * len(shapes), list(range(1, len(shapes) + 1))

    def evaluate(self, results, metric="Accuracy", logger=None):
        """Official TuSimple Accuracy / FP / FN (+F1) on the first label file."""
        if len(self.label_files) != 1:
            raise ValueError("Evaluation expects a single TuSimple label file.")
        h_samples = {s["raw_file"]: s["h_samples"] for s in self.samples}
        preds = []
        for result in tqdm(results):
            raw_file = result["meta"]["sub_img_name"]
            ys = np.array(h_samples[raw_file], dtype=float) / self.ori_h
            lanes = []
            for lane in result["result"]["lanes"]:
                xs = lane(ys)
                valid = (xs >= 0) & (xs < 1)
                lanes.append(np.where(valid, xs * self.ori_w, -2.0).tolist())
            preds.append(dict(raw_file=raw_file, lanes=lanes))
        return eval_predictions(
            preds, self.label_files[0], logger=get_root_logger(log_level="INFO")
        )
