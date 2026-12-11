#!/usr/bin/env python3
"""使用训练得到的最优权重对未参与训练的新视频运行推理，保存结果视频与关键帧截图。"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def apply_orientation(frame: np.ndarray, meta_angle: float) -> np.ndarray:
    angle = int(round(meta_angle)) % 360
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="对预留测试视频进行 YOLO 推理")
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/train/weights/best.pt"), help="最优权重路径")
    parser.add_argument("--source", type=Path, required=True, help="未参与训练的新视频路径")
    parser.add_argument("--imgsz", type=int, default=480, help="推理输入尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--max-edge", type=int, default=1280, help="输出视频长边上限，0 表示原尺寸")
    parser.add_argument("--device", type=str, default="", help="设备：留空自动选择，或指定 0 / cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/detect/predict"), help="输出目录")
    parser.add_argument("--save-samples", type=int, default=6, help="均匀导出用于 README 展示的结果截图张数")
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f"输入视频不存在: {args.source}")

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orient_auto = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
    orient_meta = cap.get(cv2.CAP_PROP_ORIENTATION_META) if orient_auto == 0 else 0.0

    angle = int(round(orient_meta)) % 360
    width, height = (raw_h, raw_w) if angle in (90, 270) else (raw_w, raw_h)
    if args.max_edge and max(width, height) > args.max_edge:
        scale = args.max_edge / max(width, height)
        width = max(2, int(round(width * scale)) // 2 * 2)
        height = max(2, int(round(height * scale)) // 2 * 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_video = args.output_dir / f"{args.source.stem}_pred.mp4"
    writer = cv2.VideoWriter(
        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    sample_indices = set()
    if args.save_samples > 0 and total_frames > 0:
        sample_indices = set(
            int(i) for i in np.linspace(0, max(0, total_frames - 1), num=args.save_samples)
        )
        samples_dir = args.output_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights))
    detected_frames = 0
    total_boxes = 0
    conf_sum = 0.0
    per_class_boxes: dict[str, int] = {}
    processed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if orient_meta:
            frame = apply_orientation(frame, orient_meta)
        if (frame.shape[1], frame.shape[0]) != (width, height):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        result = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device or None,
            verbose=False,
        )[0]
        annotated = result.plot()
        writer.write(annotated)

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            detected_frames += 1
            total_boxes += len(boxes)
            conf_sum += float(boxes.conf.sum().item())
            for cid in boxes.cls.tolist():
                cname = result.names[int(cid)]
                per_class_boxes[cname] = per_class_boxes.get(cname, 0) + 1

        if processed in sample_indices:
            cv2.imwrite(
                str(args.output_dir / "samples" / f"{args.source.stem}_pred_{processed:06d}.jpg"),
                annotated,
            )
        processed += 1

    cap.release()
    writer.release()

    stats = {
        "source_video": args.source.name,
        "output_video": str(out_video),
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "processed_frames": processed,
        "detected_frames": detected_frames,
        "detection_frame_ratio": round(detected_frames / processed, 4) if processed else 0.0,
        "total_boxes": total_boxes,
        "per_class_boxes": per_class_boxes,
        "avg_confidence": round(conf_sum / total_boxes, 4) if total_boxes else 0.0,
        "conf_threshold": args.conf,
    }
    stats_path = args.output_dir / f"{args.source.stem}_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"推理完成，结果视频: {out_video} ({width}x{height} @ {fps:.2f}fps)")
    print(f"总帧数: {processed} | 检出帧数: {detected_frames} ({stats['detection_frame_ratio']*100:.1f}%) | 平均置信度: {stats['avg_confidence']:.4f}")
    print(f"各类别检测框总数: {per_class_boxes}")


if __name__ == "__main__":
    main()
