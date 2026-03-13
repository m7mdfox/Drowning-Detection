"""
download_datasets.py
--------------------
Downloads all four confirmed drowning detection datasets.
Run this once before training.

Usage:
    python download_datasets.py
"""

import os
import sys

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
os.makedirs(DATASETS_DIR, exist_ok=True)


def download_kaggle():
    """Dataset 1: leenahma yolov11 drowning detection (Kaggle)"""
    print("\n[1/4] Downloading Kaggle: leenahma/yolov11-drowning-detection-dataset")
    try:
        import kagglehub
        path = kagglehub.dataset_download("leenahma/yolov11-drowning-detection-dataset")
        print(f"      ✅ Saved to: {path}")
        return path
    except ImportError:
        print("      ❌ kagglehub not installed. Run: pip install kagglehub")
    except Exception as e:
        print(f"      ❌ Error: {e}")
    return None


def download_roboflow_dataset(workspace: str, project: str, version: int,
                               api_key: str, label: str, num: str):
    """Generic Roboflow dataset downloader."""
    print(f"\n[{num}] Downloading Roboflow: {workspace}/{project} v{version}")
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        proj = rf.workspace(workspace).project(project)
        dataset = proj.version(version).download(
            "yolov8",   # Download as YOLOv8 format (compatible with ultralytics)
            location=os.path.join(DATASETS_DIR, label),
        )
        print(f"      ✅ Saved to: {dataset.location}")
        return dataset.location
    except ImportError:
        print("      ❌ roboflow not installed. Run: pip install roboflow")
    except Exception as e:
        print(f"      ❌ Error: {e}")
    return None


def main():
    print("=" * 60)
    print("  Drowning Detection — Dataset Downloader")
    print(f"  Output directory: {DATASETS_DIR}")
    print("=" * 60)

    results = {}

    # 1. Kaggle dataset
    results["kaggle_leenahma"] = download_kaggle()

    # 2. Roboflow: beachpoolsafety swimming-drowning-detection v8
    results["roboflow_swimming_drowning"] = download_roboflow_dataset(
        workspace="beachpoolsafety",
        project="swimming-drowning-detection",
        version=8,
        api_key="unauthorized",   # Public dataset
        label="swimming_drowning_v8",
        num="2/4",
    )

    # 3. Roboflow: DrowningDetectionTracking v2
    results["roboflow_tracking"] = download_roboflow_dataset(
        workspace="drowningdetection-2zzxz",
        project="drowningdetectiontracking",
        version=2,
        api_key="085E53miILvCveinKqTH",
        label="drowning_tracking_v2",
        num="3/4",
    )

    # 4. Roboflow: Pool Safety - Pool Drowning Detection v1
    results["roboflow_pool_safety"] = download_roboflow_dataset(
        workspace="pool-safety",
        project="pool-drowning-detection",
        version=1,
        api_key="085E53miILvCveinKqTH",
        label="pool_safety_v1",
        num="4/4",
    )

    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)
    for name, path in results.items():
        status = f"✅ {path}" if path else "❌ Failed"
        print(f"  {name:<35} {status}")

    successful = sum(1 for p in results.values() if p)
    print(f"\n  {successful}/{len(results)} datasets downloaded successfully.")
    print(f"  All datasets saved under: {DATASETS_DIR}")
    print("\nNext step: run train_model.py to fine-tune the classifier.")


if __name__ == "__main__":
    main()
