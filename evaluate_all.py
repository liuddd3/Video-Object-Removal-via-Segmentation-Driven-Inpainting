"""Unified evaluation for all pipelines. Computes mask + video metrics."""
import json, sys
from pathlib import Path

import numpy as np
import part1 as p1


def evaluate_pipeline(name, restored_frames, masks, frames_dir, annot_dir, fps=30.0,
                      json_out=None):
    """Compute all metrics for one pipeline run and optionally save JSON.

    Args:
        name: pipeline name (e.g. "P1_optimal", "P4")
        restored_frames: list of restored BGR uint8 frames
        masks: list of binary uint8 masks (0/255)
        frames_dir: path to original DAVIS JPEG frames
        annot_dir: path to DAVIS GT annotations
        fps: FPS for loading originals
        json_out: optional path to save metrics JSON

    Returns:
        dict of metrics
    """
    h, w = restored_frames[0].shape[:2]
    orig_frames, _ = p1.read_input_frames(frames_dir, fps)
    n = min(len(orig_frames), len(restored_frames))

    # Mask quality — ensure masks are 2D
    masks_2d = [np.squeeze(m) if m.ndim == 3 else m for m in masks]
    gt_masks = p1.load_mask_sequence(annot_dir, (h, w))
    iou_mean, iou_recall, ious = p1.evaluate_mask_quality(masks_2d, gt_masks, jr_threshold=0.5)
    bf1s = [p1.boundary_f1(pred, gt) for pred, gt in zip(masks_2d, gt_masks)]
    bf1_mean = float(np.mean(bf1s)) if bf1s else 0.0

    # --- Video quality ---
    psnrs_raw = [p1.compute_psnr(orig_frames[i], restored_frames[i]) for i in range(n)]
    ssims_raw = [p1.compute_ssim(orig_frames[i], restored_frames[i]) for i in range(n)]
    lpipss_raw = [p1.compute_lpips(orig_frames[i], restored_frames[i]) for i in range(n)]

    # Full-frame (skip inf from unchanged frames)
    psnrs_full = [v for v in psnrs_raw if v != float('inf')]
    ssims_full = [v for v in ssims_raw if not np.isinf(v)]
    lpipss_full = [v for v in lpipss_raw if not np.isinf(v)]
    psnr_full = float(np.mean(psnrs_full)) if psnrs_full else 0.0
    ssim_full = float(np.mean(ssims_full)) if ssims_full else 0.0
    lpips_full = float(np.mean(lpipss_full)) if lpipss_full else 0.0

    # Background-only (frames where masks exist)
    psnrs_bg = [psnrs_raw[i] for i in range(n)
                if np.any(masks_2d[i] > 0) and psnrs_raw[i] != float('inf')]
    ssims_bg = [ssims_raw[i] for i in range(n)
                if np.any(masks_2d[i] > 0) and not np.isinf(ssims_raw[i])]
    psnr_bg = float(np.mean(psnrs_bg)) if psnrs_bg else 0.0
    ssim_bg = float(np.mean(ssims_bg)) if ssims_bg else 0.0

    # PSNR inf count
    inf_count = sum(1 for v in psnrs_raw if v == float('inf'))

    metrics = {
        'pipeline': name,
        'frames': n,
        'IoU_mean': round(iou_mean, 4),
        'IoU_recall': round(iou_recall, 4),
        'Boundary_F1': round(bf1_mean, 4),
        'PSNR_full': round(psnr_full, 2),
        'SSIM_full': round(ssim_full, 4),
        'LPIPS_full': round(lpips_full, 4),
        'PSNR_bg': round(psnr_bg, 2),
        'SSIM_bg': round(ssim_bg, 4),
        'inf_frame_count': inf_count,
    }

    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(json_out, 'w') as f:
            json.dump(metrics, f, indent=2)

    return metrics


def compute_mask_metrics(pred_masks, gt_masks, hw=None):
    """Compute mask-only metrics (IoU, Boundary F1) without frame metrics.

    Args:
        pred_masks: list of binary uint8 masks (0/255)
        gt_masks: list of binary uint8 GT masks
        hw: optional (h, w) tuple for loading GT if gt_masks is a dir path

    Returns:
        dict with IoU_mean, IoU_recall, Boundary_F1
    """
    masks_2d = [np.squeeze(m) if m.ndim == 3 else m for m in pred_masks]
    if isinstance(gt_masks, (str, Path)):
        if hw is None:
            raise ValueError('hw required when gt_masks is a path')
        gt_masks = p1.load_mask_sequence(str(gt_masks), hw)

    iou_mean, iou_recall, ious = p1.evaluate_mask_quality(masks_2d, gt_masks, jr_threshold=0.5)
    bf1s = [p1.boundary_f1(pred, gt) for pred, gt in zip(masks_2d, gt_masks)]
    bf1_mean = float(np.mean(bf1s)) if bf1s else 0.0

    return {
        'IoU_mean': round(iou_mean, 4),
        'IoU_recall': round(iou_recall, 4),
        'Boundary_F1': round(bf1_mean, 4),
    }


def print_metrics(metrics):
    """Print metrics block."""
    print(f"\n  {'='*50}")
    print(f"  [{metrics['pipeline']}]  {metrics['frames']} frames")
    print(f"  {'='*50}")
    for k, v in metrics.items():
        if k not in ('pipeline', 'frames'):
            print(f"  {k:<22s}: {v}")


def main():
    """CLI: evaluate a single pipeline output.

    Usage:
      python evaluate_all.py \\
        --name P4 \\
        --restored-dir pipeline4_outputs/bmx-trees/frames \\
        --masks-dir pipeline4_outputs/bmx-trees/masks \\
        --frames-dir DAVIS-2017-trainval-480p/DAVIS/JPEGImages/480p/bmx-trees \\
        --annot-dir DAVIS-2017-trainval-480p/DAVIS/Annotations/480p/bmx-trees \\
        --json-out results/P4_bmx-trees.json
    """
    import argparse
    ap = argparse.ArgumentParser(description='Unified Pipeline Evaluator')
    ap.add_argument('--name', required=True, help='Pipeline name')
    ap.add_argument('--restored-dir', help='Directory of restored frames (PNG)')
    ap.add_argument('--restored-video', help='Restored video file')
    ap.add_argument('--masks-dir', required=True, help='Directory of predicted masks')
    ap.add_argument('--frames-dir', required=True, help='DAVIS JPEG frames dir')
    ap.add_argument('--annot-dir', required=True, help='DAVIS GT annotations dir')
    ap.add_argument('--json-out', help='Path to save metrics JSON')
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    # Load masks
    mask_paths = sorted(Path(args.masks_dir).glob('*.png'))
    if not mask_paths:
        mask_paths = sorted(Path(args.masks_dir).glob('*.jpg'))
    if not mask_paths:
        print(f'ERROR: No masks found in {args.masks_dir}')
        sys.exit(1)

    h, w = cv2.imread(str(mask_paths[0]), cv2.IMREAD_GRAYSCALE).shape
    masks = []
    for mp in mask_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = np.squeeze(m)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append((m > 0).astype(np.uint8) * 255)

    # Load restored frames
    if args.restored_dir:
        frame_paths = sorted(Path(args.restored_dir).glob('*.png'))
        if not frame_paths:
            frame_paths = sorted(Path(args.restored_dir).glob('*.jpg'))
        restored = [cv2.imread(str(p)) for p in frame_paths]
    elif args.restored_video:
        restored, _ = p1.read_input_frames(args.restored_video, args.fps)
    else:
        print('ERROR: Need --restored-dir or --restored-video')
        sys.exit(1)

    metrics = evaluate_pipeline(
        name=args.name,
        restored_frames=restored,
        masks=masks,
        frames_dir=args.frames_dir,
        annot_dir=args.annot_dir,
        fps=args.fps,
        json_out=args.json_out,
    )
    print_metrics(metrics)


if __name__ == '__main__':
    import cv2
    main()
