from __future__ import annotations

from pathlib import Path

import numpy as np

from tb_dino.data.manifest import read_manifest
from tb_dino.data.preprocess import preprocess_bitemporal
from tb_dino.data.raster import write_geotiff


def test_bitemporal_preprocessing(tmp_path: Path) -> None:
    directories = {
        name: tmp_path / name for name in ("A", "B", "label")
    }
    for directory in directories.values():
        directory.mkdir()
    profile = {
        "driver": "GTiff",
        "height": 40,
        "width": 40,
        "count": 3,
        "dtype": "uint8",
    }
    for index in range(5):
        name = f"scene_{index}.tif"
        first = np.zeros((3, 40, 40), np.uint8)
        second = first.copy()
        second[:, 10:20, 10:20] = 255
        label = np.zeros((1, 40, 40), np.uint8)
        label[:, 10:20, 10:20] = 1
        write_geotiff(directories["A"] / name, first, profile)
        write_geotiff(directories["B"] / name, second, profile)
        write_geotiff(
            directories["label"] / name,
            label,
            {**profile, "count": 1},
        )
    output = tmp_path / "prepared"
    counts = preprocess_bitemporal(
        {
            "image_a_dir": str(directories["A"]),
            "image_b_dir": str(directories["B"]),
            "mask_dir": str(directories["label"]),
            "output_dir": str(output),
            "patch_size": 32,
            "stride": 32,
            "seed": 1,
            "split": {"train": 0.6, "val": 0.2, "test": 0.2},
        }
    )
    assert sum(counts.values()) == 20
    records = read_manifest(output / "train.jsonl", validate_files=True)
    assert all(len(record.images) == 2 for record in records)

