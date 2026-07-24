#!/usr/bin/env python3
"""
download_eval_benchmarks.py

Downloads evaluation benchmarks for GUI grounding and normalizes them
to a unified format compatible with Gemma 4 (y,x ordering, 0-1000 scale).

Benchmarks:
  - ScreenSpot-v2  (OS-Copilot/ScreenSpot-v2 on HF)
  - ScreenSpot-Pro (likaixin/ScreenSpot-Pro on HF)

Output: eval_benchmarks/{benchmark}/
  - samples.json  — unified format
  - images/       — screenshot PNGs

Unified sample format:
  {
    "image_path": "eval_benchmarks/screenspot_v2/images/0001.png",
    "instruction": "Click the search bar",
    "gt_point": [y, x],           # Gemma 4 (y,x), 0-1000 scale
    "gt_bbox": [y1, x1, y2, x2], # Gemma 4 (y,x), 0-1000 scale, if available
    "platform": "desktop",
    "source": "screenspot_v2"
  }

Usage:
    python scripts/download_eval_benchmarks.py
    python scripts/download_eval_benchmarks.py --benchmarks screenspot_v2
    python scripts/download_eval_benchmarks.py --benchmarks screenspot_v2,screenspot_pro
"""
import argparse
import io
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT  = _HERE.parent

EVAL_DIR = ROOT / "eval_benchmarks"

ALL_BENCHMARKS = ["screenspot_v2", "screenspot_pro"]


def normalize_point_to_gemma4(x_frac: float, y_frac: float) -> list:
    """Convert fractional (0-1) coords to Gemma 4 (y,x) at 0-1000 scale."""
    y = max(0, min(1000, round(y_frac * 1000)))
    x = max(0, min(1000, round(x_frac * 1000)))
    return [y, x]


def normalize_bbox_to_gemma4(x1_frac: float, y1_frac: float, x2_frac: float, y2_frac: float) -> list:
    """Convert fractional (0-1) bbox to Gemma 4 [y1,x1,y2,x2] at 0-1000 scale."""
    return [
        max(0, min(1000, round(y1_frac * 1000))),
        max(0, min(1000, round(x1_frac * 1000))),
        max(0, min(1000, round(y2_frac * 1000))),
        max(0, min(1000, round(x2_frac * 1000))),
    ]


def normalize_pixel_point_to_gemma4(px: float, py: float, img_w: int, img_h: int) -> list:
    """Convert pixel coords to Gemma 4 (y,x) at 0-1000 scale."""
    x_frac = px / img_w if img_w > 0 else 0
    y_frac = py / img_h if img_h > 0 else 0
    return normalize_point_to_gemma4(x_frac, y_frac)


def normalize_pixel_bbox_to_gemma4(x1: float, y1: float, x2: float, y2: float,
                                    img_w: int, img_h: int) -> list:
    """Convert pixel bbox to Gemma 4 [y1,x1,y2,x2] at 0-1000 scale."""
    return normalize_bbox_to_gemma4(
        x1 / img_w, y1 / img_h,
        x2 / img_w, y2 / img_h,
    )


def download_screenspot_v2(out_dir: Path) -> list:
    """Download ScreenSpot-v2 — 3 JSONs (desktop/mobile/web) + screenshots.zip.

    load_dataset() can't infer this layout (the images are in a ZIP referenced
    by filename, not a column), so we download the files directly.
    """
    import zipfile
    from huggingface_hub import hf_hub_download
    from PIL import Image

    REPO = "OS-Copilot/ScreenSpot-v2"
    print("  Downloading OS-Copilot/ScreenSpot-v2 (direct) ...")

    zip_path = hf_hub_download(REPO, filename="screenspotv2_image.zip",
                               repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)
    zip_name_index = {Path(n).name: n for n in zf.namelist()
                      if not n.endswith("/")}

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    for platform, jf in [("desktop", "screenspot_desktop_v2.json"),
                         ("mobile",  "screenspot_mobile_v2.json"),
                         ("web",     "screenspot_web_v2.json")]:
        jp = hf_hub_download(REPO, filename=jf, repo_type="dataset")
        entries = json.loads(Path(jp).read_text(encoding="utf-8"))
        print(f"    {platform}: {len(entries)} entries")

        for i, item in enumerate(entries):
            img_name = item.get("img_filename") or item.get("image") or ""
            instruction = item.get("instruction", "") or item.get("text", "")
            bbox = item.get("bbox", [])

            zip_key = zip_name_index.get(Path(img_name).name)
            if not zip_key:
                continue

            out_img = img_dir / f"{platform}_{i:05d}.png"
            if not out_img.exists():
                data = zf.read(zip_key)
                with Image.open(io.BytesIO(data)) as im:
                    im.convert("RGB").save(out_img, format="PNG")

            with Image.open(out_img) as im:
                img_w, img_h = im.size

            gt_point = gt_bbox = None
            if bbox and len(bbox) == 4:
                # ScreenSpot-v2 uses [x, y, w, h] pixels.
                x, y, w, h = bbox
                x1, y1, x2, y2 = x, y, x + w, y + h
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                gt_point = normalize_pixel_point_to_gemma4(cx, cy, img_w, img_h)
                gt_bbox = normalize_pixel_bbox_to_gemma4(x1, y1, x2, y2,
                                                        img_w, img_h)

            samples.append({
                "image_path": str(out_img.relative_to(ROOT)),
                "instruction": instruction,
                "gt_point": gt_point,
                "gt_bbox": gt_bbox,
                "platform": platform,
                "source": "screenspot_v2",
            })

    zf.close()
    return samples


def download_screenspot_pro(out_dir: Path) -> list:
    """Download ScreenSpot-Pro — 25 per-app JSONs + loose PNG screenshots.

    Repo layout:
      annotations/<app>_<os>.json            — 25 annotation files
      images/<app>_<os>/<screenshot>.png     — matching screenshots

    Direct file download (load_dataset can't infer this layout).
    """
    import shutil
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    REPO = "likaixin/ScreenSpot-Pro"
    print("  Downloading likaixin/ScreenSpot-Pro (direct) ...")

    all_files = HfApi().list_repo_files(REPO, repo_type="dataset")
    ann_files = [f for f in all_files if f.startswith("annotations/") and f.endswith(".json")]
    print(f"    {len(ann_files)} annotation files")

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    idx = 0
    for af in ann_files:
        try:
            jp = hf_hub_download(REPO, filename=af, repo_type="dataset")
            entries = json.loads(Path(jp).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"    skip {af}: {e}")
            continue

        for item in entries:
            img_rel = item.get("img_filename") or item.get("image") or ""
            instruction = item.get("instruction", "") or item.get("text", "")
            bbox = item.get("bbox", [])

            if not img_rel:
                continue

            try:
                src_img = hf_hub_download(REPO, filename=img_rel, repo_type="dataset")
            except Exception:
                src_img = hf_hub_download(REPO, filename=f"images/{img_rel}",
                                          repo_type="dataset")

            out_img = img_dir / f"{idx:05d}.png"
            if not out_img.exists():
                with Image.open(src_img) as im:
                    im.convert("RGB").save(out_img, format="PNG")
            with Image.open(out_img) as im:
                img_w, img_h = im.size

            gt_point = gt_bbox = None
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                gt_point = normalize_pixel_point_to_gemma4(cx, cy, img_w, img_h)
                gt_bbox = normalize_pixel_bbox_to_gemma4(x1, y1, x2, y2, img_w, img_h)

            samples.append({
                "image_path": str(out_img.relative_to(ROOT)),
                "instruction": instruction,
                "gt_point": gt_point,
                "gt_bbox": gt_bbox,
                "platform": item.get("platform", "desktop"),
                "application": item.get("application", Path(af).stem),
                "source": "screenspot_pro",
            })
            idx += 1
            if idx % 100 == 0:
                print(f"    … {idx} kept")

    return samples


DOWNLOADERS = {
    "screenspot_v2": download_screenspot_v2,
    "screenspot_pro": download_screenspot_pro,
}


def main():
    parser = argparse.ArgumentParser(description="Download eval benchmarks")
    parser.add_argument(
        "--benchmarks", type=str, default=",".join(ALL_BENCHMARKS),
        help="Comma-separated list of benchmarks to download",
    )
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args()

    benchmarks = [b.strip() for b in args.benchmarks.split(",")]

    print(f"Downloading eval benchmarks to {args.output_dir}\n")

    for name in benchmarks:
        if name not in DOWNLOADERS:
            print(f"  Unknown benchmark: {name} (available: {list(DOWNLOADERS.keys())})")
            continue

        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        samples_file = out_dir / "samples.json"
        if samples_file.exists():
            existing = json.loads(samples_file.read_text(encoding="utf-8"))
            print(f"  [{name}] Already downloaded ({len(existing)} samples) — skipping")
            continue

        print(f"  [{name}] Downloading...")
        samples = DOWNLOADERS[name](out_dir)

        if samples:
            samples_file.write_text(
                json.dumps(samples, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"  [{name}] Saved {len(samples)} samples → {samples_file}")

            valid_points = sum(1 for s in samples if s["gt_point"] is not None)
            valid_bboxes = sum(1 for s in samples if s["gt_bbox"] is not None)
            print(f"  [{name}] Valid points: {valid_points}, Valid bboxes: {valid_bboxes}")
        else:
            print(f"  [{name}] No samples downloaded")
        print()

    print("Done. Next: python scripts/03_create_splits.py")


if __name__ == "__main__":
    main()
