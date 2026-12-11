#!/usr/bin/env python3
"""使用最优权重在独立 test 集上运行评估，保存图表并导出 Precision / Recall / mAP 指标。"""

import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="在 test 集上评估 YOLO 模型")
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/train/weights/best.pt"), help="最优权重路径")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"), help="data.yaml 路径")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批大小")
    parser.add_argument("--device", type=str, default="", help="设备：留空自动选择，或指定 0 / cpu")
    parser.add_argument("--project", type=str, default="runs/detect", help="输出根目录")
    parser.add_argument("--name", type=str, default="test_eval", help="评估输出子目录名")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    summary = {
        "weights": str(args.weights),
        "split": "test",
        "overall": {
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
        },
        "per_class": {},
    }

    for idx, cls_idx in enumerate(metrics.box.ap_class_index):
        cls_name = metrics.names[int(cls_idx)]
        summary["per_class"][cls_name] = {
            "precision": round(float(metrics.box.p[idx]), 4),
            "recall": round(float(metrics.box.r[idx]), 4),
            "mAP50": round(float(metrics.box.ap50[idx]), 4),
            "mAP50_95": round(float(metrics.box.ap[idx]), 4),
        }

    out_dir = Path(metrics.save_dir)
    out_json = out_dir / "metrics.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    o = summary["overall"]
    print("\n=== 测试集评估指标（可直接复制到 README） ===")
    print("| 类别 | Precision | Recall | mAP50 | mAP50-95 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print(f"| **All** | {o['precision']:.4f} | {o['recall']:.4f} | {o['mAP50']:.4f} | {o['mAP50_95']:.4f} |")
    for cls_name, vals in summary["per_class"].items():
        print(f"| {cls_name} | {vals['precision']:.4f} | {vals['recall']:.4f} | {vals['mAP50']:.4f} | {vals['mAP50_95']:.4f} |")
    print(f"\n完整 JSON 指标已保存至: {out_json}")


if __name__ == "__main__":
    main()
