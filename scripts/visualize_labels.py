#!/usr/bin/env python3
"""从已划分的 YOLO 数据集中随机抽样并绘制标注框拼图，用于检查标注质量及 README 展示。"""

import argparse
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PALETTE = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
]


def load_names(data_yaml: Path) -> dict[int, str]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw = cfg["names"]
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    return {int(k): str(v) for k, v in raw.items()}


def draw_yolo_boxes(img_bgr, label_path: Path, names: dict[int, str]):
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    if not label_path.exists():
        return canvas

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = (float(v) for v in parts[1:])
        x1 = max(0, int((xc - bw / 2) * w))
        y1 = max(0, int((yc - bh / 2) * h))
        x2 = min(w - 1, int((xc + bw / 2) * w))
        y2 = min(h - 1, int((yc + bh / 2) * h))

        color = PALETTE[cls_id % len(PALETTE)]
        thickness = max(2, int(round(min(h, w) / 250)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = names.get(cls_id, str(cls_id))
        font_scale = max(0.55, min(h, w) / 900)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 YOLO 标注示例拼图")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"), help="data.yaml 路径")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="all", help="抽样来源集合")
    parser.add_argument("--rows", type=int, default=2, help="拼图行数")
    parser.add_argument("--cols", type=int, default=3, help="拼图列数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output", type=Path, default=Path("runs/annotation_samples.png"), help="输出图片路径")
    args = parser.parse_args()

    dataset_root = args.data.resolve().parent
    names = load_names(args.data)
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)

    candidates: list[tuple[str, Path, Path]] = []
    for split in splits:
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                candidates.append((split, img_path, lbl_path))

    if not candidates:
        raise FileNotFoundError("未找到可用于可视化的图片。")

    rng = random.Random(args.seed)
    count = min(args.rows * args.cols, len(candidates))
    chosen = rng.sample(candidates, count)

    fig, axes = plt.subplots(args.rows, args.cols, figsize=(args.cols * 4.5, args.rows * 3.4))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (split, img_path, lbl_path) in zip(axes_list, chosen):
        img = cv2.imread(str(img_path))
        vis = draw_yolo_boxes(img, lbl_path, names)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"[{split}] {img_path.name}", fontsize=9)
        ax.axis("off")

    for ax in axes_list[count:]:
        ax.axis("off")

    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"标注示例图已保存至: {args.output}")


if __name__ == "__main__":
    main()
