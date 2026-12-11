#!/usr/bin/env python3
"""使用 Ultralytics YOLO 在自建数据集上微调目标检测模型。"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 YOLO 目标检测模型")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="预训练权重（如 yolo11n.pt / yolov8n.pt）")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"), help="data.yaml 路径")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=480, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批大小（CPU 或显存较小时可调小）")
    parser.add_argument("--device", type=str, default="", help="设备：留空自动选择，或指定 0 / cpu")
    parser.add_argument("--workers", type=int, default=2, help="数据加载线程数（Windows 报错可设为 0）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--patience", type=int, default=25, help="早停耐心轮数")
    parser.add_argument("--hsv-v", type=float, default=0.88, help="明度增强幅度（跨明暗光照场景建议调大）")
    parser.add_argument("--degrees", type=float, default=20.0, help="随机旋转角度范围")
    parser.add_argument("--flipud", type=float, default=0.2, help="上下翻转概率")
    parser.add_argument("--project", type=str, default="runs/detect", help="结果输出根目录")
    parser.add_argument("--name", type=str, default="train", help="本次实验子目录名")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        seed=args.seed,
        patience=args.patience,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        flipud=args.flipud,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
    )
    print(f"训练完成，结果目录: {results.save_dir}")
    print(f"最优权重路径: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
