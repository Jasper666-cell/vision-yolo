#!/usr/bin/env python3
"""从原始视频中按固定帧间隔或时间间隔抽帧，自动处理手机竖屏旋转，并支持模糊与重复帧过滤。"""

import argparse
from pathlib import Path
import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def sanitize_stem(name: str) -> str:
    return "_".join(name.strip().split())


def apply_orientation(frame: np.ndarray, meta_angle: float) -> np.ndarray:
    """根据视频容器中的旋转元数据将画面转正（兼容 iPhone MOV 竖屏视频）。"""
    angle = int(round(meta_angle)) % 360
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def resize_max_edge(frame: np.ndarray, max_edge: int | None) -> np.ndarray:
    """若图像长边超过 max_edge，则按原比例等比缩放。"""
    if not max_edge or max_edge <= 0:
        return frame
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return frame
    scale = max_edge / longest
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def laplacian_variance(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_frame_diff(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(prev_gray, curr_gray)))


def extract_video(
    video_path: Path,
    output_dir: Path,
    frame_step: int | None,
    interval_sec: float | None,
    blur_thresh: float,
    diff_thresh: float,
    max_edge: int | None,
    max_frames: int | None,
    jpeg_quality: int,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orient_auto = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
    orient_meta = cap.get(cv2.CAP_PROP_ORIENTATION_META) if orient_auto == 0 else 0.0

    if interval_sec is not None:
        step = max(1, int(round(fps * interval_sec)))
    else:
        step = max(1, frame_step or 15)

    stem = sanitize_stem(video_path.stem)
    saved = 0
    skipped_blur = 0
    skipped_dup = 0
    prev_saved_gray = None
    frame_idx = 0
    out_shape = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            if orient_meta:
                frame = apply_orientation(frame, orient_meta)
            frame = resize_max_edge(frame, max_edge)

            if blur_thresh > 0 and laplacian_variance(frame) < blur_thresh:
                skipped_blur += 1
            else:
                small_gray = cv2.cvtColor(
                    cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY
                )
                if (
                    diff_thresh > 0
                    and prev_saved_gray is not None
                    and mean_frame_diff(prev_saved_gray, small_gray) < diff_thresh
                ):
                    skipped_dup += 1
                else:
                    out_path = output_dir / f"{stem}_{frame_idx:06d}.jpg"
                    cv2.imwrite(
                        str(out_path),
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                    )
                    prev_saved_gray = small_gray
                    out_shape = f"{frame.shape[1]}x{frame.shape[0]}"
                    saved += 1
                    if max_frames is not None and saved >= max_frames:
                        break

        frame_idx += 1

    cap.release()
    return {
        "video": video_path.name,
        "stem": stem,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "step": step,
        "out_shape": out_shape or "-",
        "saved": saved,
        "skipped_blur": skipped_blur,
        "skipped_dup": skipped_dup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="按固定间隔从视频目录批量抽帧")
    parser.add_argument("--input-dir", type=Path, default=Path("raw_videos"), help="原始视频目录")
    parser.add_argument("--output-dir", type=Path, default=Path("extracted_frames"), help="抽帧输出目录")
    parser.add_argument("--frame-step", type=int, default=15, help="每隔多少帧抽取 1 帧（默认 15）")
    parser.add_argument("--interval-sec", type=float, default=None, help="每隔多少秒抽取 1 帧（设置后优先于 --frame-step）")
    parser.add_argument("--blur-thresh", type=float, default=0.0, help="清晰度阈值（拉普拉斯方差，大于 0 时启用）")
    parser.add_argument("--diff-thresh", type=float, default=0.0, help="去重阈值（相邻保存帧平均灰度差，大于 0 时启用）")
    parser.add_argument("--max-edge", type=int, default=1280, help="输出图片长边上限，0 表示保持原始分辨率（默认 1280）")
    parser.add_argument("--max-frames-per-video", type=int, default=None, help="单个视频最多保存帧数")
    parser.add_argument("--quality", type=int, default=92, help="保存 JPEG 质量（1-100，默认 92）")
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {args.input_dir}")

    videos = sorted(
        p for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        raise FileNotFoundError(f"在 {args.input_dir} 中未找到视频文件（支持: {sorted(VIDEO_EXTS)}）")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0
    print(f"{'视频文件':<16} {'输出尺寸':<11} {'FPS':>6} {'总帧数':>6} {'步长':>5} {'保存':>5} {'模糊':>5} {'重复':>5}")
    print("-" * 68)
    for video_path in videos:
        stats = extract_video(
            video_path=video_path,
            output_dir=args.output_dir,
            frame_step=args.frame_step,
            interval_sec=args.interval_sec,
            blur_thresh=args.blur_thresh,
            diff_thresh=args.diff_thresh,
            max_edge=args.max_edge if args.max_edge > 0 else None,
            max_frames=args.max_frames_per_video,
            jpeg_quality=args.quality,
        )
        total_saved += stats["saved"]
        print(
            f"{stats['video']:<16} {stats['out_shape']:<11} {stats['fps']:>6.2f} "
            f"{stats['total_frames']:>6d} {stats['step']:>5d} {stats['saved']:>5d} "
            f"{stats['skipped_blur']:>5d} {stats['skipped_dup']:>5d}"
        )

    print("-" * 68)
    print(f"抽帧完成，共保存 {total_saved} 张图片到: {args.output_dir}")
    if total_saved < 60:
        print("提示：当前图片数少于作业最低要求（60 张），请调小 --frame-step / --interval-sec 或补充视频。")


if __name__ == "__main__":
    main()
