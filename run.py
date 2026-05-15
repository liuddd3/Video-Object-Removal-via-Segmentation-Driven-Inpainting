#!/usr/bin/env python3
"""Unified CLI for video object removal pipelines (P1–P4).

Pipelines:
  P1: YOLOv8-seg + Optical Flow + cv2.inpaint          (fast, no DL inpainting)
  P2: SAM2 + ProPainter                                  (best overall)
  P3: SAM3 text-prompt + ProPainter                      (text-driven, no box)
  P4: SAM2 + Stable Diffusion Inpainting                 (best visual quality)

Usage:
  # P1 on a DAVIS sequence (directory of JPEGs)
  python run.py --pipeline P1 --input DAVIS/JPEGImages/480p/blackswan --output output/blackswan_P1.mp4

  # P1 on a video file
  python run.py --pipeline P1 --input video.mp4 --output output/video_P1.mp4

  # P4 with custom SD prompt
  python run.py --pipeline P4 --input video.mp4 --output output/video_P4.mp4 \\
      --sd-prompt "clean background, photorealistic"

  # P2 (needs ProPainter repo — see README)
  python run.py --pipeline P2 --input DAVIS/JPEGImages/480p/blackswan \\
      --output output/blackswan_P2.mp4 \\
      --propainter-dir /path/to/ProPainter

  # P3 with text prompt (needs SAM3 weights + ProPainter)
  python run.py --pipeline P3 --input video.mp4 --output output/video_P3.mp4 \\
      --sam3-checkpoint sam3.pt --text-prompt "person"

  # Evaluate with GT masks
  python run.py --pipeline P1 --input frames/ --output out.mp4 --gt-masks annotations/
"""
import argparse, sys, time, os, subprocess, shutil, json
from pathlib import Path

import cv2
import numpy as np

import part1 as p1
from pipeline4 import Pipeline4, SAM2MaskGenerator
from evaluate_all import evaluate_pipeline


def run_p1(input_path, output_path, gt_masks=None, model_type='yolo', classes=None,
           dilate_iter=2, no_temporal=False, search_radius=3):
    """P1: YOLOv8-seg / Mask R-CNN + Optical Flow + cv2.inpaint."""
    frames, fps = p1.read_input_frames(input_path, 30.0)
    print(f'[P1] {len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]}')

    masks = p1.extract_dynamic_masks(frames, model_type=model_type, classes=classes,
                                     dilate_iter=dilate_iter)
    restored = []
    for i in range(len(frames)):
        if no_temporal or i == 0:
            r = p1.inpaint_single_frame(frames[i], masks[i])
        else:
            r = p1.temporal_background_fill(
                frames, masks, i, search_radius=max(1, search_radius),
                dilate_iter=max(1, dilate_iter), inpaint_radius=5)
        restored.append(r)

    p1.write_video(output_path, restored, fps)
    print(f'[P1] Saved {output_path}')

    if gt_masks:
        metrics = evaluate_pipeline('P1', restored, masks, input_path, gt_masks)
        return metrics
    return None


def find_propainter_frames(propainter_out, video_name):
    """Locate ProPainter output frames directory."""
    candidate = propainter_out / video_name / 'frames'
    if candidate.is_dir():
        return candidate
    for root, dirs, files in os.walk(str(propainter_out)):
        if 'frames' in dirs:
            p = Path(root) / 'frames'
            if any(p.glob('*.png')):
                return p
    return None


def run_propainter_pipeline(name, sam_generator, input_path, output_path,
                            propainter_dir, gt_masks=None):
    """Shared logic for P2/P3: SAM masks → ProPainter."""
    frames, fps = p1.read_input_frames(input_path, 30.0)
    h, w = frames[0].shape[:2]
    n = len(frames)
    print(f'[{name}] {n} frames, {w}x{h}')

    # Prepare work dir
    work_dir = Path(output_path).parent / f'_{name}_work'
    work_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: SAM masks
    t0 = time.time()
    masks = sam_generator.generate_masks(frames, video_source=input_path)
    mask_dir = work_dir / 'masks'
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(masks):
        cv2.imwrite(str(mask_dir / f'{i:05d}.png'), m)
    print(f'[{name}] SAM masks: {time.time()-t0:.1f}s')

    # Stage 2: ProPainter
    frames_dir = work_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(frames_dir / f'{i:05d}.jpg'), f)

    pp_out = work_dir / 'propainter_out'
    if pp_out.exists():
        shutil.rmtree(str(pp_out))
    pp_out.mkdir(parents=True, exist_ok=True)

    propainter_script = Path(propainter_dir) / 'inference_propainter.py'
    cmd = [sys.executable, str(propainter_script),
           '-i', str(frames_dir.resolve()),
           '-m', str(mask_dir.resolve()),
           '-o', str(pp_out.resolve()),
           '--save_frames', '--save_fps', str(int(fps)),
           '--resize_ratio', '0.75', '--subvideo_length', '50',
           '--neighbor_length', '8', '--ref_stride', '12', '--fp16']

    print(f'[{name}] Running ProPainter...')
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, cwd=str(propainter_dir))
    for line in proc.stdout:
        if line.rstrip():
            print(f'  [PP] {line.rstrip()}')
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ProPainter failed (code {proc.returncode})')

    # Stage 3: Collect output
    pp_frames_dir = find_propainter_frames(pp_out, frames_dir.name)
    if pp_frames_dir is None:
        raise RuntimeError(f'ProPainter output frames not found under {pp_out}')

    restored = []
    for fp in sorted(pp_frames_dir.glob('*.png')):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        restored.append(img)
    while len(restored) < n:
        restored.append(frames[len(restored)].copy())

    p1.write_video(output_path, restored, fps)
    elapsed = time.time() - t0
    print(f'[{name}] Saved {output_path} ({elapsed:.1f}s)')

    # Cleanup work dir
    shutil.rmtree(str(work_dir))

    if gt_masks:
        metrics = evaluate_pipeline(name, restored, masks, input_path, gt_masks)
        metrics['runtime_s'] = round(elapsed, 1)
        return metrics
    return None


def run_p2(input_path, output_path, sam2_checkpoint, propainter_dir, gt_masks=None):
    """P2: SAM2 + ProPainter."""
    sam2 = SAM2MaskGenerator(checkpoint=sam2_checkpoint, model_cfg='sam2_hiera_l.yaml')
    return run_propainter_pipeline('P2', sam2, input_path, output_path,
                                   propainter_dir, gt_masks)


def run_p3(input_path, output_path, sam3_checkpoint, text_prompt, propainter_dir,
           gt_masks=None):
    """P3: SAM3 text-prompt + ProPainter."""
    import sam3
    from sam3 import build_sam3_predictor

    class SAM3Wrapper:
        def __init__(self, checkpoint):
            self.device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
            self._predictor = build_sam3_predictor(checkpoint_path=checkpoint, version='sam3')

        def generate_masks(self, frames, video_source=None):
            if video_source is None:
                import tempfile
                tmp = tempfile.mkdtemp(prefix='sam3_')
                for i, f in enumerate(frames):
                    cv2.imwrite(os.path.join(tmp, f'{i:05d}.jpg'), f)
                video_source = tmp
            predictor = self._predictor
            h, w = frames[0].shape[:2]
            response = predictor.handle_request({
                'type': 'start_session', 'resource_path': video_source,
            })
            sid = response['session_id']
            try:
                response = predictor.handle_request({
                    'type': 'add_prompt', 'session_id': sid,
                    'frame_index': 0, 'text': text_prompt,
                })
                frame_masks = {}
                for fr in predictor.handle_stream_request({
                    'type': 'propagate_in_video', 'session_id': sid,
                    'propagation_direction': 'both',
                }):
                    fi = fr['frame_index']
                    m = fr['outputs']['out_binary_masks']
                    frame_masks[fi] = (m.any(axis=0).astype(np.uint8)*255) if m.size > 0 \
                        else np.zeros((h, w), dtype=np.uint8)
                result = []
                for i in range(len(frames)):
                    m = frame_masks.get(i, np.zeros((h, w), dtype=np.uint8))
                    if m.shape[:2] != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    result.append(m)
                return result
            finally:
                predictor.handle_request({'type': 'close_session', 'session_id': sid})

    sam3_wrapper = SAM3Wrapper(sam3_checkpoint)
    return run_propainter_pipeline('P3', sam3_wrapper, input_path, output_path,
                                   propainter_dir, gt_masks)


def run_p4(input_path, output_path, sam2_checkpoint, sd_model, sd_steps,
           sd_guidance, sd_prompt, sd_negative_prompt, keyframe_interval, blend_width):
    """P4: SAM2 + Stable Diffusion Inpainting."""
    pipeline = Pipeline4(
        sam_checkpoint=sam2_checkpoint,
        sd_model=sd_model,
        keyframe_interval=keyframe_interval,
        blend_width=blend_width,
    )
    frames, fps = p1.read_input_frames(input_path, 30.0)
    work_dir = Path(output_path).parent / '_P4_work'
    work_dir.mkdir(parents=True, exist_ok=True)
    pipeline.run(
        input_path=input_path,
        output_path=output_path,
        fps_for_images=fps,
        sd_prompt=sd_prompt,
        sd_negative_prompt=sd_negative_prompt,
        sd_steps=sd_steps,
        sd_guidance=sd_guidance,
        save_masks_dir=str(work_dir / 'masks'),
        save_frames_dir=str(work_dir / 'restored_frames'),
    )
    print(f'[P4] Saved {output_path}')

    metrics = None
    if gt_masks:
        restored = []
        for fp in sorted((work_dir / 'restored_frames').glob('*.png')):
            img = cv2.imread(str(fp))
            if img is not None:
                restored.append(img)
        masks = []
        for fp in sorted((work_dir / 'masks').glob('*.png')):
            m = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                masks.append((m > 0).astype(np.uint8) * 255)
        if restored and masks:
            metrics = evaluate_pipeline('P4', restored, masks, input_path, gt_masks)
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Video Object Removal Pipelines (P1–P4)')
    parser.add_argument('--pipeline', required=True, choices=['P1', 'P2', 'P3', 'P4'])
    parser.add_argument('--input', required=True, help='Input video (.mp4) or DAVIS frames dir')
    parser.add_argument('--output', required=True, help='Output video path (.mp4)')
    parser.add_argument('--gt-masks', help='DAVIS annotations dir for evaluation')

    # P1 options
    parser.add_argument('--model-type', default='yolo', choices=['yolo', 'maskrcnn'])
    parser.add_argument('--classes', nargs='*', type=int, help='COCO class IDs')
    parser.add_argument('--dilate-iter', type=int, default=2)
    parser.add_argument('--no-temporal', action='store_true')
    parser.add_argument('--search-radius', type=int, default=3)

    # P2/P3 options
    parser.add_argument('--propainter-dir', help='Path to ProPainter repository')
    parser.add_argument('--sam2-checkpoint', default='sam2_hiera_large.pt')
    parser.add_argument('--sam3-checkpoint', default='sam3.pt')
    parser.add_argument('--text-prompt', default='person', help='SAM3 text prompt')

    # P4 options
    parser.add_argument('--sd-model', default='runwayml/stable-diffusion-inpainting')
    parser.add_argument('--sd-steps', type=int, default=20)
    parser.add_argument('--sd-guidance', type=float, default=7.5)
    parser.add_argument('--sd-prompt', default='realistic background, high quality, natural scene')
    parser.add_argument('--sd-negative-prompt', default='blurry, distorted, artifacts, people')
    parser.add_argument('--keyframe-interval', type=int, default=10)
    parser.add_argument('--blend-width', type=int, default=5)

    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    pipeline_fn = {
        'P1': lambda: run_p1(args.input, args.output, args.gt_masks,
                              args.model_type, args.classes, args.dilate_iter,
                              args.no_temporal, args.search_radius),
        'P2': lambda: run_p2(args.input, args.output, args.sam2_checkpoint,
                              args.propainter_dir, args.gt_masks),
        'P3': lambda: run_p3(args.input, args.output, args.sam3_checkpoint,
                              args.text_prompt, args.propainter_dir, args.gt_masks),
        'P4': lambda: run_p4(args.input, args.output, args.sam2_checkpoint,
                              args.sd_model, args.sd_steps, args.sd_guidance,
                              args.sd_prompt, args.sd_negative_prompt,
                              args.keyframe_interval, args.blend_width),
    }

    if args.pipeline in ('P2', 'P3') and not args.propainter_dir:
        parser.error(f'--propainter-dir is required for {args.pipeline}')

    metrics = pipeline_fn[args.pipeline]()
    if metrics:
        print(f'  IoU={metrics["IoU_mean"]:.4f}  PSNR={metrics["PSNR_full"]:.2f}  '
              f'SSIM={metrics["SSIM_mean"]:.4f}')


if __name__ == '__main__':
    main()
