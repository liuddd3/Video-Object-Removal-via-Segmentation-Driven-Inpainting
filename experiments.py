"""Experiment runner: determines optimal combination of segmentation model, mask dilation, and repair strategy for video object removal."""

import argparse
import sys
from pathlib import Path

import numpy as np

import part1 as p1


def run_experiment(exp_name, *, input_path, original_frames_path, gt_mask_dir, output_dir,
                   model_type, class_names, dilate_iter, no_temporal, search_radius=15,
                   skip_motion_filter=False, temporal_gap_fill=False):
    """Run one experiment configuration and return metrics dict."""
    print(f"\n{'='*60}")
    print(f"  Running: {exp_name}")
    print(f"  model={model_type}  dilate_iter={dilate_iter}  no_temporal={no_temporal}")
    print(f"{'='*60}")

    frames, fps = p1.read_input_frames(input_path, 30.0)
    h, w = frames[0].shape[:2]

    # --- load model ---
    if model_type == 'yolo':
        from ultralytics import YOLO
        model = YOLO('yolov8n-seg.pt')
        keep_ids = p1.build_class_id_set(model.names, class_names)
    else:
        import torchvision
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
        name_to_id = {v: k for k, v in p1.COCO_CLASS_NAMES.items()}
        keep_ids = {name_to_id[n] for n in class_names if n in name_to_id}

    # --- extract masks ---
    if model_type == 'yolo':
        masks = p1.extract_dynamic_masks(
            frames, model, None, keep_ids,
            motion_thresh=1.5, min_points=8,
            dilate_kernel=9, dilate_iter=dilate_iter,
            temporal_gap_fill=temporal_gap_fill,
            skip_motion_filter=skip_motion_filter,
        )
    else:
        masks = p1.extract_dynamic_masks_maskrcnn(
            frames, model, None, keep_ids,
            motion_thresh=1.5, min_points=8,
            dilate_kernel=9, dilate_iter=dilate_iter,
            temporal_gap_fill=temporal_gap_fill,
            skip_motion_filter=skip_motion_filter,
        )

    # --- restore background ---
    restored = p1.temporal_background_fill(
        frames, masks,
        search_radius=search_radius,
        inpaint_radius=3.0, inpaint_method='telea',
        no_temporal=no_temporal,
    )

    # --- save output ---
    output_path = str(Path(output_dir) / f"{exp_name}.mp4")
    p1.write_video(output_path, restored, fps)

    metrics = {'exp_name': exp_name, 'model_type': model_type,
               'dilate_iter': dilate_iter, 'no_temporal': no_temporal}

    # --- mask quality (IoU) ---
    if gt_mask_dir:
        gt_masks = p1.load_mask_sequence(gt_mask_dir, (h, w))
        jm, jr, ious = p1.evaluate_mask_quality(masks, gt_masks, jr_threshold=0.5)
        bf1s = [p1.boundary_f1(pred, gt) for pred, gt in zip(masks, gt_masks)]
        mean_bf1 = float(np.mean(bf1s)) if bf1s else 0.0
        metrics['IoU_mean'] = jm
        metrics['IoU_recall'] = jr
        metrics['Boundary_F1'] = mean_bf1

    # --- video quality (PSNR/SSIM) ---
    if original_frames_path:
        orig_frames, _ = p1.read_input_frames(original_frames_path, fps)
        n = min(len(orig_frames), len(restored))
        # Full-frame PSNR/SSIM — skip inf frames (empty masks = unchanged output)
        psnrs_full_raw = [p1.compute_psnr(orig_frames[i], restored[i]) for i in range(n)]
        ssims_full_raw = [p1.compute_ssim(orig_frames[i], restored[i]) for i in range(n)]
        psnrs_full = [v for v in psnrs_full_raw if v != float('inf')]
        ssims_full = [v for v in ssims_full_raw if not np.isinf(v)]
        metrics['PSNR_full'] = float(np.mean(psnrs_full)) if psnrs_full else 0.0
        metrics['SSIM_full'] = float(np.mean(ssims_full)) if ssims_full else 0.0
        metrics['PSNR_full_inf_count'] = len(psnrs_full_raw) - len(psnrs_full)
        # Background-only PSNR/SSIM (exclude masked regions — higher = better background preservation)
        psnrs_bg_raw = []; ssims_bg_raw = []
        for i in range(n):
            if np.any(masks[i] > 0):
                psnrs_bg_raw.append(psnrs_full_raw[i])
                ssims_bg_raw.append(ssims_full_raw[i])
        psnrs_bg = [v for v in psnrs_bg_raw if v != float('inf')]
        ssims_bg = [v for v in ssims_bg_raw if not np.isinf(v)]
        metrics['PSNR_bg'] = float(np.mean(psnrs_bg)) if psnrs_bg else 0.0
        metrics['SSIM_bg'] = float(np.mean(ssims_bg)) if ssims_bg else 0.0

    return metrics


def print_table(rows, title, key_metrics):
    """Print a comparison table. Returns the best row by the first metric."""
    print(f"\n{'='*75}")
    print(f"  {title}")
    print(f"{'='*75}")
    header = f"{'Experiment':<30}" + "".join(f"{m:>14}" for m in key_metrics)
    print(header)
    print("-" * (30 + 14 * len(key_metrics)))
    best_row = None
    best_val = -1
    for row in rows:
        vals = ""
        for m in key_metrics:
            v = row.get(m)
            if isinstance(v, float):
                vals += f"{v:>14.4f}"
            else:
                vals += f"{str(v):>14}"
        print(f"{row['exp_name']:<30}{vals}")
        first = row.get(key_metrics[0])
        if isinstance(first, float) and first > best_val:
            best_val = first
            best_row = row
        elif best_row is None:
            best_row = row
    if best_row:
        first_key = key_metrics[0]
        best_first = best_row.get(first_key, 'N/A')
        if isinstance(best_first, float):
            print(f"\n  >> Best: {best_row['exp_name']}  ({first_key}={best_first:.4f})")
        else:
            print(f"\n  >> Best: {best_row['exp_name']}")
    return best_row


def main():
    ap = argparse.ArgumentParser(description='Part 1 modular experiment runner')
    ap.add_argument('--davis-root', type=str, required=True,
                    help='Path to DAVIS dataset root (e.g. DAVIS-2017-trainval-480p/DAVIS)')
    ap.add_argument('--seq', type=str, required=True,
                    help='DAVIS sequence name (e.g. bear, blackswan, bmx-trees)')
    ap.add_argument('--output-dir', type=str, default='./exp_outputs',
                    help='Directory for experiment output videos')
    ap.add_argument('--classes', type=str, default='person',
                    help='Dynamic class names (comma-separated)')
    args = ap.parse_args()

    davis_root = Path(args.davis_root)
    seq = args.seq
    class_names = [x.strip() for x in args.classes.split(',') if x.strip()]

    frames_dir = davis_root / 'JPEGImages' / '480p' / seq
    annot_dir = davis_root / 'Annotations' / '480p' / seq
    output_dir = Path(args.output_dir) / seq
    output_dir.mkdir(parents=True, exist_ok=True)

    if not frames_dir.is_dir():
        print(f"Available sequences in {davis_root / 'JPEGImages' / '480p'}:")
        for p in sorted((davis_root / 'JPEGImages' / '480p').iterdir()):
            print(f"  {p.name}")
        sys.exit(1)

    print(f"Input frames : {frames_dir}")
    print(f"GT masks     : {annot_dir}")
    print(f"Output dir   : {output_dir}")
    print(f"Classes      : {class_names}")

    input_path = str(frames_dir)
    gt_mask_dir = str(annot_dir) if annot_dir.is_dir() else None
    original_frames_path = str(frames_dir)

    # ================================================================
    # Stage 1: Choose segmentation model (no dilation, no temporal)
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"  STAGE 1: Segmentation Model Selection")
    print(f"  Fixed: No Dilation + No Temporal Propagation")
    print(f"{'#'*60}")

    stage1_results = []
    for model_type in ['yolo', 'maskrcnn']:
        exp_name = f"Exp1-{1 if model_type=='yolo' else 2}_{model_type}"
        metrics = run_experiment(
            exp_name, input_path=input_path, original_frames_path=original_frames_path,
            gt_mask_dir=gt_mask_dir, output_dir=str(output_dir),
            model_type=model_type, class_names=class_names,
            dilate_iter=0, no_temporal=True,
        )
        stage1_results.append(metrics)

    best_s1 = print_table(stage1_results,
                          "Stage 1: YOLOv8-seg vs Mask R-CNN",
                          ['IoU_mean', 'IoU_recall', 'Boundary_F1'])
    best_model = best_s1['model_type']
    print(f"\n  => M = {best_model}")

    # ================================================================
    # Stage 2: Dilation? (best model, no temporal)
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"  STAGE 2: Dilation Decision")
    print(f"  Fixed: M={best_model} + No Temporal")
    print(f"{'#'*60}")

    stage2_results = []
    for dil_iter in [1, 0]:
        dil_label = 'dil' if dil_iter > 0 else 'noDil'
        exp_name = f"Exp1-{3 if dil_iter>0 else 4}_{best_model}_{dil_label}"
        metrics = run_experiment(
            exp_name, input_path=input_path, original_frames_path=original_frames_path,
            gt_mask_dir=gt_mask_dir, output_dir=str(output_dir),
            model_type=best_model, class_names=class_names,
            dilate_iter=dil_iter, no_temporal=True,
        )
        stage2_results.append(metrics)

    best_s2 = print_table(stage2_results,
                          f"Stage 2: Dilation vs No Dilation (model={best_model})",
                          ['IoU_mean', 'IoU_recall', 'Boundary_F1'])
    dilate_iter_best = 1 if best_s2['dilate_iter'] > 0 else 0
    print(f"\n  => Dilation = {'Yes' if dilate_iter_best > 0 else 'No'}")

    # ================================================================
    # Stage 3: Repair strategy (best model + best dilation)
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"  STAGE 3: Repair Strategy Selection")
    print(f"  Fixed: M={best_model} + Dilation={'Yes' if dilate_iter_best>0 else 'No'}")
    print(f"{'#'*60}")

    stage3_results = []
    for no_temp in [False, True]:
        temp_label = 'Temp' if not no_temp else 'noTemp'
        exp_name = f"Exp1-{5 if not no_temp else 6}_{best_model}_dil{dilate_iter_best}_{temp_label}"
        metrics = run_experiment(
            exp_name, input_path=input_path, original_frames_path=original_frames_path,
            gt_mask_dir=gt_mask_dir, output_dir=str(output_dir),
            model_type=best_model, class_names=class_names,
            dilate_iter=dilate_iter_best, no_temporal=no_temp,
            search_radius=15,
        )
        stage3_results.append(metrics)

    best_s3 = print_table(stage3_results,
                          f"Stage 3: Temporal vs Pure Inpaint (model={best_model}, dil={dilate_iter_best})",
                          ['PSNR_full', 'SSIM_full', 'IoU_mean', 'IoU_recall'])

    # For Stage 3, lower PSNR_full = more aggressive removal (better for our task).
    # But if both are very close, use SSIM_full (higher = better background preservation).
    # We also show PSNR_bg/SSIM_bg for reference.
    print(f"\n  Stage 3 detail (background-only preservation):")
    for row in stage3_results:
        psnr_bg = row.get('PSNR_bg', float('nan'))
        ssim_bg = row.get('SSIM_bg', float('nan'))
        print(f"    {row['exp_name']:<35} PSNR_bg={psnr_bg:.4f}  SSIM_bg={ssim_bg:.4f}")

    use_temporal = not best_s3['no_temporal'] if 'no_temporal' in best_s3 else True

    # ================================================================
    # Final summary
    # ================================================================
    print(f"\n{'='*70}")
    print(f"  FINAL OPTIMAL BASELINE (Part 1)")
    print(f"{'='*70}")
    print(f"  Segmentation : {best_model.upper()}")
    print(f"  Dilation     : {'Yes (iter=1)' if dilate_iter_best > 0 else 'No (iter=0)'}")
    print(f"  Repair       : {'Temporal Background Propagation' if use_temporal else 'Pure cv2.inpaint'}")
    print(f"\n  Best Stage 1 metrics (M):")
    print(f"    IoU_mean={best_s1['IoU_mean']:.4f}  IoU_recall={best_s1['IoU_recall']:.4f}  BF1={best_s1['Boundary_F1']:.4f}")
    print(f"  Best Stage 2 metrics (D):")
    print(f"    IoU_mean={best_s2['IoU_mean']:.4f}  IoU_recall={best_s2['IoU_recall']:.4f}  BF1={best_s2['Boundary_F1']:.4f}")
    print(f"  Best Stage 3 metrics (T):")
    print(f"    PSNR_full={best_s3['PSNR_full']:.4f}  SSIM_full={best_s3['SSIM_full']:.4f}")
    psnr_bg = best_s3.get('PSNR_bg', float('nan'))
    ssim_bg = best_s3.get('SSIM_bg', float('nan'))
    print(f"    PSNR_bg={psnr_bg:.4f}  SSIM_bg={ssim_bg:.4f}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
