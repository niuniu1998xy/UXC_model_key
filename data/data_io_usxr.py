import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data._utils.collate import default_collate
from other import (
    us_train_data_transforms,
    x_train_data_transforms,
    val_test_data_transforms,
)

US_VIEWS = ["NG", "NJ", "RG", "SE", "SH", "WG", "WJ"]
XR_VIEWS = ["TF", "PF"]
CLIN_COLS = ["SEX", "age", "bmi", "womac", "injuryk", "kl_bl"]

def _to_abs(root: str, p: str) -> str:
    if not isinstance(p, str) or not p.strip():
        return ""
    p = p.strip()
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(root, p))

def _basename_or_idx(row: pd.Series, col: str, idx: int) -> str:
    p = row.get(col, "")
    if isinstance(p, str) and p.strip():
        return os.path.basename(p)
    return f"idx_{idx}"

def _sample_key(row: pd.Series, idx: int, preferred_col: Optional[str] = None) -> str:
    if preferred_col and preferred_col in row and pd.notna(row[preferred_col]):
        return str(row[preferred_col])
    if "ID" in row and pd.notna(row["ID"]):
        return str(row["ID"])
    return f"idx_{idx}"

def compute_per_view_stats(train_csv, data_root, view_to_col, max_images_per_view=512, resize_to=None):
    df = pd.read_csv(train_csv)
    stats = {}
    for view, col in view_to_col.items():
        sum_ = np.zeros(3, dtype=np.float64)
        sqsum = np.zeros(3, dtype=np.float64)
        n_px = 0
        cnt = 0
        for _, row in df.iterrows():
            if cnt >= max_images_per_view:
                break
            p = _to_abs(data_root, row.get(col, ""))
            if not p or not os.path.exists(p):
                continue
            try:
                im = Image.open(p).convert("RGB")
                if resize_to:
                    im = im.resize(resize_to)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                flat = arr.reshape(-1, 3)
                sum_ += flat.sum(0)
                sqsum += (flat ** 2).sum(0)
                n_px += arr.shape[0] * arr.shape[1]
                cnt += 1
            except Exception:
                continue
        if n_px == 0:
            raise ValueError(f"No valid images found for view {view} in {train_csv}")
        mean = sum_ / n_px
        std = np.sqrt(np.maximum(sqsum / n_px - mean ** 2, 1e-8))
        stats[view] = (tuple(mean), tuple(std))
    return stats

def compute_clin_mean_std(train_csv: str, clin_cols: List[str]) -> Dict[str, Tuple[float, float]]:
    df = pd.read_csv(train_csv)
    stats = {}
    for c in clin_cols:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce").astype(float)
        mean = float(x.mean(skipna=True))
        std = float(x.std(skipna=True, ddof=0))
        if not np.isfinite(mean):
            raise ValueError(f"Invalid mean for clinical column: {c}")
        if (not np.isfinite(std)) or std < 1e-8:
            raise ValueError(f"Invalid std for clinical column: {c}")
        stats[c] = (mean, std)
    return stats


class ImageViewDataset(Dataset):
    def __init__(
        self,
        csv_file,  data_root,  view, view_col,
        label_col="label", sample_key_col=None,  transform=None, drop_missing=True,
    ):
        self.df = pd.read_csv(csv_file)
        self.data_root = data_root
        self.view = view
        self.view_col = view_col
        self.label_col = label_col
        self.sample_key_col = sample_key_col
        self.tf = transform

        self.keep_idx = []
        for i, row in self.df.iterrows():
            p = _to_abs(data_root, row[view_col]) if pd.notna(row[view_col]) else ""
            if drop_missing and (not p or not os.path.exists(p)):
                continue
            self.keep_idx.append(i)

    def __len__(self):
        return len(self.keep_idx)

    def __getitem__(self, k):
        idx = self.keep_idx[k]
        row = self.df.iloc[idx]
        p = _to_abs(self.data_root, row[self.view_col]) if pd.notna(row[self.view_col]) else ""
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"Image not found: {p}")
        img = Image.open(p).convert("RGB")

        img_t = self.tf(img) if self.tf else img
        y = int(row[self.label_col])
        sk = _sample_key(row, idx, self.sample_key_col)

        return img_t, torch.tensor(y), {"sample_key": sk}

class ClinicDataset(Dataset):
    def __init__(self, csv_file, clin_cols, label_col="label", sample_key_col=None, clin_mean_std=None):
        self.df = pd.read_csv(csv_file)
        self.clin_cols = clin_cols
        self.label_col = label_col
        self.sample_key_col = sample_key_col
        self.stats = clin_mean_std or {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        vals = []
        for c in self.clin_cols:
            if c not in self.df.columns or pd.isna(row[c]):
                raise ValueError(f"Missing clinical value in column {c}, row {idx}")
            v = float(row[c])

            if c in self.stats:
                mean, std = self.stats[c]
                std = std if std > 1e-8 else 1.0
                v = (v - mean) / std
            vals.append(v)

        clin = torch.tensor(vals, dtype=torch.float32)
        y = int(row[self.label_col])
        sk = _sample_key(row, idx, self.sample_key_col)

        return clin, torch.tensor(y), {"sample_key": sk}

def collate_with_keys(batch):
    xs, ys, metas = zip(*batch)
    meta_out = {"sample_key": [m["sample_key"] for m in metas]}
    return default_collate(xs), default_collate(ys), meta_out

def build_per_view_datasets(
    train_csv, val_csv, test_csv, data_root,
    us_path_cols, xr_path_cols,
    label_col="label", sample_key_col=None,
    img_size=224, estimate_stats_from_train=True,
    stats_max_images_per_view=512, stats_resize_to=(224, 224),
    train_hflip_p=0.5,
):
    if estimate_stats_from_train:
        us_mean_std = compute_per_view_stats(train_csv, data_root, us_path_cols, stats_max_images_per_view, stats_resize_to)
        xr_mean_std = compute_per_view_stats(train_csv, data_root, xr_path_cols, stats_max_images_per_view, stats_resize_to)
    else:
        us_mean_std = {v: ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) for v in us_path_cols}
        xr_mean_std = {v: ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) for v in xr_path_cols}

    per_view_ds = {}
    for mode, path_cols, tf_train_fn, tf_eval_fn in [
        ("US", us_path_cols, us_train_data_transforms, val_test_data_transforms),
        ("XR", xr_path_cols, x_train_data_transforms, val_test_data_transforms)
    ]:
        for v, col in path_cols.items():
            m, s = (us_mean_std if mode == "US" else xr_mean_std)[v]
            tf_train = tf_train_fn(img_size, mean=list(m), std=list(s), hflip_p=train_hflip_p)
            tf_eval = tf_eval_fn(img_size, mean=list(m), std=list(s))
            per_view_ds[(mode, v)] = {
                "train": ImageViewDataset(train_csv, data_root, v, col, label_col, sample_key_col, tf_train),
                "val": ImageViewDataset(val_csv, data_root, v, col, label_col, sample_key_col, tf_eval),
                "test": ImageViewDataset(test_csv, data_root, v, col, label_col, sample_key_col, tf_eval),
            }

    clin_mean_std = compute_clin_mean_std(train_csv, CLIN_COLS)
    clinic_ds = {
        "train": ClinicDataset(train_csv, CLIN_COLS, label_col, sample_key_col, clin_mean_std=clin_mean_std),
        "val": ClinicDataset(val_csv, CLIN_COLS, label_col, sample_key_col, clin_mean_std=clin_mean_std),
        "test": ClinicDataset(test_csv, CLIN_COLS, label_col, sample_key_col, clin_mean_std=clin_mean_std),
    }

    return per_view_ds, clinic_ds, clin_mean_std

def make_loaders_per_view(per_view_ds, clinic_ds, batch_size_img=64, batch_size_clin=256,
                          num_workers=4, pin_memory=True, shuffle_train=True):

    per_view_ld = {
        key: {
            "train": DataLoader(split_map["train"], batch_size=batch_size_img, shuffle=shuffle_train,
                                num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_with_keys),
            "val": DataLoader(split_map["val"], batch_size=batch_size_img, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_with_keys),
            "test": DataLoader(split_map["test"], batch_size=batch_size_img, shuffle=False,
                               num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_with_keys),
        }
        for key, split_map in per_view_ds.items()
    }

    clinic_ld = {
        s: DataLoader(
            clinic_ds[s],
            batch_size=batch_size_clin,
            shuffle=shuffle_train if s == "train" else False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_with_keys,
        )
        for s in ("train", "val", "test")
    }
    return per_view_ld, clinic_ld


def get_usxr_dataloaders(
    data_root: str, img_size: int = 224,
    batch_size_img: int = 64, batch_size_clin: int = 256,
    num_workers: int = 4, pin_memory: bool = True,
    shuffle_train: bool = True,
    estimate_stats_from_train: bool = True,
    stats_max_images_per_view: int = 512,
    stats_resize_to: Tuple[int, int] = (224, 224),
    train_hflip_p: float = 0.5,
    label_col: str = "label",
    sample_key_col: Optional[str] = None,
):
    train_csv = os.path.join(data_root, "C&G_labels", "train.csv")
    val_csv = os.path.join(data_root, "C&G_labels", "val.csv")
    test_csv = os.path.join(data_root, "C&G_labels", "test.csv")

    us_path_cols = {v: f"path{v}" for v in US_VIEWS}
    xr_path_cols = {v: f"path{v}" for v in XR_VIEWS}

    per_view_ds, clinic_ds, clin_mean_std = build_per_view_datasets(
        train_csv, val_csv, test_csv, data_root,
        us_path_cols, xr_path_cols,
        label_col, sample_key_col, img_size,
        estimate_stats_from_train, stats_max_images_per_view,
        stats_resize_to, train_hflip_p,
    )

    per_view_ld, clinic_ld = make_loaders_per_view(
        per_view_ds, clinic_ds, batch_size_img, batch_size_clin,
        num_workers, pin_memory, shuffle_train
    )

    us_loaders = {view: per_view_ld[("US", view)] for view in US_VIEWS if ("US", view) in per_view_ld}
    xr_loaders = {view: per_view_ld[("XR", view)] for view in XR_VIEWS if ("XR", view) in per_view_ld}

    return us_loaders, xr_loaders, clinic_ld, clin_mean_std


class MultiModalDataset(Dataset):
    def __init__(self, data_root, split, us_loaders, xr_loaders, clin_mean_std,
                 us_views=None, xr_views=None):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.us_views = us_views or US_VIEWS
        self.xr_views = xr_views or XR_VIEWS
        self.clin_mean_std = clin_mean_std

        csv_path = os.path.join(data_root, "C&G_labels", f"{split}.csv")
        self.df = pd.read_csv(csv_path)

        missing = [c for c in CLIN_COLS if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing clinical columns in {split}.csv: {missing}")

        self.tf_us = {v: us_loaders[v][split].dataset.tf for v in self.us_views}
        self.tf_xr = {v: xr_loaders[v][split].dataset.tf for v in self.xr_views}

        self.keep_idx = [
            i for i, row in self.df.iterrows()
            if all(
                os.path.exists(_to_abs(self.data_root, row.get(f"path{v}", "")))
                for v in self.us_views + self.xr_views
            )
        ]

    def __len__(self):
        return len(self.keep_idx)

    def __getitem__(self, k):
        idx = self.keep_idx[k]
        row = self.df.iloc[idx]

        us_imgs = [
            self.tf_us[v](Image.open(_to_abs(self.data_root, row.get(f"path{v}", ""))).convert("RGB"))
            for v in self.us_views]
        xr_imgs = [
            self.tf_xr[v](Image.open(_to_abs(self.data_root, row.get(f"path{v}", ""))).convert("RGB"))
            for v in self.xr_views]

        clin_vals = []
        for c in CLIN_COLS:
            v = float(row[c])
            if c in self.clin_mean_std:
                mean, std = self.clin_mean_std[c]
                v = (v - mean) / (std if std > 1e-8 else 1.0)
            clin_vals.append(v)

        return (
            torch.stack(us_imgs, dim=0),
            torch.stack(xr_imgs, dim=0),
            torch.tensor(clin_vals, dtype=torch.float32),
            int(row["label"]),
            _sample_key(row, idx)
        )


def get_multimodal_dataloaders(
    data_root: str, img_size: int = 224,  batch_size: int = 8,
    num_workers: int = 4, pin_memory: bool = True, shuffle_train: bool = True,
    balance: bool = True,
):
    us_loaders, xr_loaders, _, clin_mean_std = get_usxr_dataloaders(
        data_root=data_root, img_size=img_size,
        batch_size_img=batch_size, num_workers=num_workers,
        pin_memory=pin_memory, shuffle_train=shuffle_train
    )

    datasets = { s: MultiModalDataset(data_root, s, us_loaders, xr_loaders, clin_mean_std)
        for s in ("train", "val", "test")  }

    if balance:
        labels = datasets["train"].df["label"].to_numpy(dtype=np.int64)
        cw = {c: 1.0 / n for c, n in zip(*np.unique(labels, return_counts=True))}
        sampler = WeightedRandomSampler(
            [cw[c] for c in labels], len(labels), replacement=True
        )
        train_loader = DataLoader(datasets["train"], batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers, pin_memory=pin_memory)
    else:
        train_loader = DataLoader(datasets["train"], batch_size=batch_size,
                                  shuffle=shuffle_train, num_workers=num_workers, pin_memory=pin_memory)

    loaders = {
        "train": train_loader,
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin_memory),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=pin_memory),
        "trainval": DataLoader(ConcatDataset([datasets["train"], datasets["val"]]),
                               batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=pin_memory),
        "clin_feature_names": CLIN_COLS,
    }
    return loaders

