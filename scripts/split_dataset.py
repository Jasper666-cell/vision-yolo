#!/usr/bin/env python3
"""按视频来源分组划分 YOLO 数据集（train / val / test），校验标注格式并生成 data.yaml。"""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_video_id(stem: str) -> str:
    """从形如 video01_000120 的主名中提取视频来源前缀 video01。"""
    if "_" not in stem:
        raise ValueError(f"文件名 '{stem}' 缺少下划线，无法按 '<视频名>_<帧号>' 提取视频来源。")
    return stem.rsplit("_", 1)[0]


def validate_yolo_label(label_path: Path, num_classes: int) -> list[int]:
    """校验单个 YOLO 标签文件合法性，并返回其中所有目标的类别编号。"""
    class_ids: list[int] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return class_ids

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} 字段数应为 5，实际为 {len(parts)}")
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_no} 数值解析失败: {raw_line}") from exc

        if not (0 <= cls_id < num_classes):
            raise ValueError(f"{label_path}:{line_no} 类别编号 {cls_id} 超出范围 [0, {num_classes - 1}]")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{label_path}:{line_no} 归一化坐标越界: {raw_line}")
        class_ids.append(cls_id)

    return class_ids


def write_data_yaml(output_dir: Path, names: list[str]) -> Path:
    data = {
        "path": "dataset",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(names)},
    }
    yaml_path = output_dir / "data.yaml"
    header = "# YOLO 数据集配置文件（如提示找不到路径，可将 path 改为 dataset 的绝对路径）\n"
    yaml_path.write_text(
        header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="按视频来源分组划分 YOLO 数据集并防止数据泄漏")
    parser.add_argument("--images-dir", type=Path, default=Path("extracted_frames"), help="图片目录")
    parser.add_argument("--labels-dir", type=Path, default=Path("extracted_labels"), help="YOLO 标签（.txt）目录")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"), help="输出 dataset 目录")
    parser.add_argument("--train-videos", nargs="+", required=True, help="划入 train 的视频前缀列表，例如 video01 video02")
    parser.add_argument("--val-videos", nargs="+", required=True, help="划入 val 的视频前缀列表，例如 video03")
    parser.add_argument("--test-videos", nargs="+", required=True, help="划入 test 的视频前缀列表，例如 video04")
    parser.add_argument("--names", nargs="+", required=True, help="按 class_id 从 0 开始排列的类别名称列表")
    parser.add_argument("--allow-empty-labels", action="store_true", help="允许保留空标注文件（纯背景负样本）")
    parser.add_argument("--clean", action="store_true", help="划分前清空目标 images/ 和 labels/ 中已有文件")
    args = parser.parse_args()

    split_map = {
        "train": set(args.train_videos),
        "val": set(args.val_videos),
        "test": set(args.test_videos),
    }

    # 检查跨集合视频重叠（防止数据泄漏）
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        overlap = split_map[a] & split_map[b]
        if overlap:
            raise ValueError(f"检测到数据泄漏风险：{a} 与 {b} 包含相同视频来源 {sorted(overlap)}")

    video_to_split = {vid: split for split, vids in split_map.items() for vid in vids}

    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            target = args.output_dir / sub / split
            if args.clean and target.exists():
                for old in target.iterdir():
                    if old.is_file() and old.name != ".gitkeep":
                        old.unlink()
            target.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in args.images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        raise FileNotFoundError(f"在 {args.images_dir} 中未找到图片。")

    img_counts: Counter[str] = Counter()
    box_counts: dict[str, Counter[int]] = {s: Counter() for s in ("train", "val", "test")}
    unassigned_videos: set[str] = set()
    missing_labels: list[str] = []
    skipped_empty = 0

    for img_path in images:
        vid = get_video_id(img_path.stem)
        split = video_to_split.get(vid)
        if split is None:
            unassigned_videos.add(vid)
            continue

        label_path = args.labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(img_path.name)
            continue

        cls_ids = validate_yolo_label(label_path, len(args.names))
        if not cls_ids and not args.allow_empty_labels:
            skipped_empty += 1
            continue

        shutil.copy2(img_path, args.output_dir / "images" / split / img_path.name)
        shutil.copy2(label_path, args.output_dir / "labels" / split / label_path.name)
        img_counts[split] += 1
        box_counts[split].update(cls_ids)

    yaml_path = write_data_yaml(args.output_dir, args.names)

    print("\n数据集划分统计（按视频来源严格隔离）：")
    print(f"{'集合':<8} {'视频来源':<28} {'图片数':>6} {'标注框分布'}")
    print("-" * 72)
    total_imgs = 0
    for split in ("train", "val", "test"):
        vids_str = ", ".join(sorted(split_map[split]))
        dist = ", ".join(f"{name}:{box_counts[split][i]}" for i, name in enumerate(args.names))
        print(f"{split:<8} {vids_str:<28} {img_counts[split]:>6d} {dist}")
        total_imgs += img_counts[split]
    print("-" * 72)
    print(f"总计有效图片: {total_imgs} 张 | 配置文件已写入: {yaml_path}")

    if skipped_empty:
        print(f"已跳过空标注图片: {skipped_empty} 张（如需保留请加 --allow-empty-labels）")
    if unassigned_videos:
        print(f"警告：以下视频前缀未分配到任何集合，已跳过: {sorted(unassigned_videos)}")
    if missing_labels:
        print(f"警告：共 {len(missing_labels)} 张图片缺少对应 .txt 标签（示例: {missing_labels[:5]}）")
    if total_imgs < 60:
        print("警告：有效图片总数少于作业要求（60 张）。")

    for split in ("train", "val", "test"):
        missing_cls = [name for i, name in enumerate(args.names) if box_counts[split][i] == 0]
        if missing_cls:
            print(f"警告：{split} 集缺少以下类别样本: {missing_cls}（作业要求三个集合均包含所有类别）")


if __name__ == "__main__":
    main()
