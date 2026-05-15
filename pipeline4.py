"""
Pipeline-4: SAM2 + Diffusion Inpainting
=========================================
1. SAM2 generates per-frame masks
2. Keyframes inpainted via Stable Diffusion + ControlNet
3. Optical-flow temporal propagation to all frames
4. Edge smoothing post-processing

Usage:
    python pipeline4.py --input video.mp4 --output out.mp4
    python pipeline4.py --input frames/ --output out.mp4 --fps 30
"""

import argparse
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


# ============================================================
#  I/O utilities (reused from part1.py pattern)
# ============================================================

def read_video(path: str) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f'No frames found: {path}')
    return frames, fps


def read_image_sequence(directory: str, fps: float) -> Tuple[List[np.ndarray], float]:
    seq_dir = Path(directory)
    if not seq_dir.is_dir():
        raise FileNotFoundError(f'Directory not found: {directory}')
    paths = sorted(p for p in seq_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f'No images found: {directory}')
    frames = []
    first_shape = None
    for p in paths:
        frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Failed to read: {p}')
        if first_shape is None:
            first_shape = frame.shape[:2]
        elif frame.shape[:2] != first_shape:
            raise ValueError(f'Size mismatch: {p}')
        frames.append(frame)
    return frames, fps


def read_input_frames(path: str, fps_for_images: float) -> Tuple[List[np.ndarray], float]:
    p = Path(path)
    if p.is_dir():
        return read_image_sequence(path, fps_for_images)
    if p.is_file():
        return read_video(path)
    raise FileNotFoundError(f'Input not found: {path}')


def write_video(path: str, frames: Sequence[np.ndarray], fps: float) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open VideoWriter: {path}')
    for f in frames:
        writer.write(f)
    writer.release()


# ============================================================
#  Module 1: SAM2 Mask Generator
# ============================================================

class SAM2MaskGenerator:
    """Generate per-frame object masks using SAM2 video predictor with YOLO prompts."""

    # COCO classes that can move on their own (animals + vehicles + people)
    _DYNAMIC_CLASS_IDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

    def __init__(self, checkpoint: str = "sam2_hiera_large.pt",
                 model_cfg: str = None,
                 device: Optional[str] = None):
        self.device = torch.device(device) if device else (
            torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.checkpoint = checkpoint
        # Resolve config path: if not given, use bundled config from sam2 package
        if model_cfg is None:
            import sam2
            model_cfg = str(Path(sam2.__file__).parent / 'sam2_hiera_l.yaml')
        self.model_cfg = model_cfg
        self._predictor = None
        self._yolo_model = None
        self._init_model()

    def _init_model(self):
        """Load SAM2 video predictor. Fall back to SAM1 if SAM2 unavailable."""
        try:
            from sam2.build_sam import build_sam2_video_predictor
            if not Path(self.checkpoint).exists():
                raise FileNotFoundError(
                    f'SAM2 checkpoint not found: {self.checkpoint}\n'
                    f'Download from: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt')
            self._predictor = build_sam2_video_predictor(
                self.model_cfg, self.checkpoint, device=str(self.device))
            print(f'[SAM2] Loaded video predictor on {self.device}')
        except (ImportError, FileNotFoundError) as e:
            print(f'[SAM2] Cannot load SAM2: {e}')
            print('[SAM2] Trying SAM1 fallback...')
            try:
                from segment_anything import sam_model_registry, SamPredictor
                self._sam1 = sam_model_registry["vit_h"](
                    checkpoint=self.checkpoint).to(self.device)
                self._sam1_predictor = SamPredictor(self._sam1)
                print(f'[SAM1] Loaded predictor on {self.device}')
            except Exception as e2:
                print(f'[SAM] Model loading failed: {e2}')
                self._predictor = None

    def _get_yolo(self):
        """Lazy-load YOLO for prompt generation."""
        if self._yolo_model is None:
            from ultralytics import YOLO
            self._yolo_model = YOLO('yolov8n-seg.pt')
        return self._yolo_model

    def _detect_dynamic_boxes(self, frame: np.ndarray) -> List[np.ndarray]:
        """Use YOLO to detect all dynamic objects, return list of xyxy boxes."""
        yolo = self._get_yolo()
        results = yolo(frame, verbose=False)
        boxes = []
        for r in results:
            if r.boxes is not None:
                for box, cls_id in zip(r.boxes.xyxy, r.boxes.cls):
                    if int(cls_id) in self._DYNAMIC_CLASS_IDS:
                        boxes.append(box.cpu().numpy().astype(np.float32))
        return boxes

    def generate_masks(self, frames: List[np.ndarray],
                       video_source: Optional[str] = None
                       ) -> List[np.ndarray]:
        """
        Generate binary masks for each frame.

        Args:
            frames: list of BGR uint8 frames
            video_source: path to original video/directory (for SAM2 init_state)
        Returns:
            list of uint8 masks (0/255)
        """
        h, w = frames[0].shape[:2]
        num_frames = len(frames)

        if self._predictor is not None:
            return self._generate_sam2(frames, video_source, w, h, num_frames)
        elif hasattr(self, '_sam1_predictor') and self._sam1_predictor is not None:
            return self._generate_sam1(frames, w, h, num_frames)
        else:
            raise RuntimeError('[SAM] No segmentation model available.')

    def _generate_sam2(self, frames, video_source, w, h, num_frames):
        """SAM2 video predictor with YOLO box prompts for all dynamic objects."""
        if video_source is not None:
            frames_path = video_source
            cleanup = False
        else:
            frames_path = tempfile.mkdtemp(prefix='sam2_frames_')
            cleanup = True
            print(f'[SAM2] Saving {num_frames} frames to {frames_path}...')
            for i, f in enumerate(frames):
                cv2.imwrite(os.path.join(frames_path, f'{i:05d}.jpg'), f)

        try:
            inference_state = self._predictor.init_state(
                video_path=frames_path,
                offload_video_to_cpu=True,
            )

            first_frame_bgr = frames[0] if frames[0].shape[-1] == 3 else cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR)
            dynamic_boxes = self._detect_dynamic_boxes(first_frame_bgr)

            if dynamic_boxes:
                print(f'[SAM2] Detected {len(dynamic_boxes)} dynamic object(s)')
                for obj_id, box in enumerate(dynamic_boxes):
                    x1, y1, x2, y2 = box
                    print(f'[SAM2]   obj {obj_id}: [{x1:.0f} {y1:.0f} {x2:.0f} {y2:.0f}]')
                    self._predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=0,
                        obj_id=obj_id,
                        box=box,
                    )
                num_objs = len(dynamic_boxes)
            else:
                cx, cy = w // 2, h // 2
                bw, bh = w // 3, h // 3
                print(f'[SAM2] No dynamic objects detected, using center box')
                self._predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=0,
                    box=np.array([cx - bw//2, cy - bh//2, cx + bw//2, cy + bh//2], dtype=np.float32),
                )
                num_objs = 1

            masks_out = [np.zeros((h, w), dtype=np.uint8) for _ in range(num_frames)]
            for frame_idx, obj_ids, video_res_masks in self._predictor.propagate_in_video(
                    inference_state, start_frame_idx=0):
                if video_res_masks is None or video_res_masks.numel() == 0:
                    continue
                # Combine masks from all tracked objects
                combined = np.zeros((h, w), dtype=np.uint8)
                for obj_idx in range(min(num_objs, video_res_masks.shape[0])):
                    mask_np = video_res_masks[obj_idx, 0].cpu().numpy()
                    if mask_np.size == 0:
                        continue
                    mask_bin = (mask_np > 0.0).astype(np.uint8) * 255
                    if mask_bin.shape[:2] != (h, w):
                        mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                    combined = cv2.bitwise_or(combined, mask_bin)
                masks_out[frame_idx] = combined

            self._predictor.reset_state(inference_state)

        finally:
            if cleanup:
                shutil.rmtree(frames_path, ignore_errors=True)

        nonempty = sum(1 for m in masks_out if m.max() > 0)
        print(f'[SAM2] Generated {nonempty}/{num_frames} non-empty masks')
        return masks_out

    def _generate_sam1(self, frames, w, h, num_frames):
        """SAM1 per-frame predictor with YOLO box prompts for all dynamic objects."""
        masks_out = []
        for i, frame in enumerate(frames):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._sam1_predictor.set_image(frame_rgb)

            dynamic_boxes = self._detect_dynamic_boxes(frame)
            combined = np.zeros((h, w), dtype=np.uint8)

            if dynamic_boxes:
                for box in dynamic_boxes:
                    masks, scores, _ = self._sam1_predictor.predict(
                        box=box[None, :], multimask_output=True)
                    best_idx = np.argmax(scores)
                    mask = (masks[best_idx] > 0).astype(np.uint8) * 255
                    if mask.shape[:2] != (h, w):
                        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    combined = cv2.bitwise_or(combined, mask)
            else:
                center = np.array([[w // 2, h // 2]])
                labels = np.array([1])
                masks, scores, _ = self._sam1_predictor.predict(
                    point_coords=center, point_labels=labels, multimask_output=True)
                best_idx = np.argmax(scores)
                combined = (masks[best_idx] > 0).astype(np.uint8) * 255
                if combined.shape[:2] != (h, w):
                    combined = cv2.resize(combined, (w, h), interpolation=cv2.INTER_NEAREST)

            masks_out.append(combined)
            if (i + 1) % 20 == 0 or i == num_frames - 1:
                print(f'[SAM1] mask {i+1}/{num_frames}')

        return masks_out


# ============================================================
#  Module 2: Stable Diffusion Inpainting + ControlNet
# ============================================================

class SDInpainter:
    """Inpaint masked regions using Stable Diffusion + optional ControlNet."""

    def __init__(self, model_id: str = "runwayml/stable-diffusion-inpainting",
                 controlnet_id: Optional[str] = None,
                 device: Optional[str] = None,
                 use_fp16: bool = True):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_fp16 = use_fp16 and self.device == 'cuda'
        self.model_id = model_id
        self.controlnet_id = controlnet_id
        self._pipe = None
        self._controlnet = None
        self._init_pipe()

    def _init_pipe(self):
        from diffusers import StableDiffusionInpaintPipeline, ControlNetModel

        dtype = torch.float16 if self.use_fp16 else torch.float32
        print(f'[SD] Loading inpainting pipeline: {self.model_id}')

        if self.controlnet_id:
            self._controlnet = ControlNetModel.from_pretrained(
                self.controlnet_id, torch_dtype=dtype)
            self._pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.model_id,
                controlnet=self._controlnet,
                torch_dtype=dtype,
                safety_checker=None,
            )
        else:
            self._pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                safety_checker=None,
            )

        self._pipe = self._pipe.to(self.device)

        # Memory optimizations
        if self.device == 'cuda':
            self._pipe.enable_attention_slicing()
            try:
                self._pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        print(f'[SD] Pipeline loaded on {self.device}')

    def inpaint(self, image: np.ndarray, mask: np.ndarray,
                prompt: str = "realistic background, high quality, photorealistic",
                negative_prompt: str = "blurry, distorted, low quality, artifacts, people, persons",
                num_inference_steps: int = 25,
                guidance_scale: float = 7.5,
                strength: float = 1.0,
                control_image: Optional[np.ndarray] = None,
                seed: int = 42) -> np.ndarray:
        """
        Inpaint a single frame.
        Args:
            image: BGR uint8 image (H, W, 3)
            mask: uint8 mask (H, W), 255 = inpainting region
            prompt: text prompt for SD
            negative_prompt: negative prompt
            num_inference_steps: diffusion steps
            guidance_scale: CFG scale
            strength: inpainting strength (1.0 = full regeneration)
            control_image: optional ControlNet guidance image
            seed: random seed
        Returns:
            inpainted BGR uint8 image (H, W, 3)
        """
        if self._pipe is None:
            raise RuntimeError('[SD] Pipeline not initialized')

        h, w = image.shape[:2]

        # Ensure dimensions are multiples of 8 for SD
        new_h = (h // 8) * 8
        new_w = (w // 8) * 8
        if new_h != h or new_w != w:
            image_resized = cv2.resize(image, (new_w, new_h))
            mask_resized = cv2.resize(mask, (new_w, new_h))
        else:
            image_resized = image
            mask_resized = mask

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        mask_rgb = mask_resized  # SD expects 255 = mask region

        # Prepare control image if provided
        extra_kwargs = {}
        if control_image is not None and self._controlnet is not None:
            control_rgb = cv2.cvtColor(
                cv2.resize(control_image, (new_w, new_h)), cv2.COLOR_BGR2RGB)
            extra_kwargs['control_image'] = control_rgb
            extra_kwargs['controlnet_conditioning_scale'] = 0.75

        generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.autocast(device_type=self.device, enabled=self.use_fp16):
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image_rgb,
                mask_image=mask_rgb,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                generator=generator,
                height=new_h,
                width=new_w,
                **extra_kwargs,
            ).images[0]

        # Convert back to BGR
        result_np = np.array(result)
        result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)

        # Resize back to original if needed
        if new_h != h or new_w != w:
            result_bgr = cv2.resize(result_bgr, (w, h))

        return result_bgr

    def inpaint_batch(self, images: List[np.ndarray], masks: List[np.ndarray],
                      **kwargs) -> List[np.ndarray]:
        """Inpaint multiple frames (processes one at a time)."""
        results = []
        for i, (img, msk) in enumerate(zip(images, masks)):
            print(f'[SD] inpainting frame {i+1}/{len(images)}')
            result = self.inpaint(img, msk, **kwargs)
            results.append(result)
        return results


# ============================================================
#  Module 3: Optical Flow Temporal Propagation
# ============================================================

class TemporalPropagator:
    """Propagate inpainted keyframe regions to non-keyframes via optical flow."""

    def __init__(self, flow_method: str = 'farneback'):
        self.flow_method = flow_method

    def compute_flow(self, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Compute dense optical flow from src to dst. Returns (H, W, 2) float32 array."""
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)

        if self.flow_method == 'farneback':
            flow = cv2.calcOpticalFlowFarneback(
                src_gray, dst_gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        elif self.flow_method == 'raft':
            raise NotImplementedError('RAFT flow not yet implemented')
        else:
            raise ValueError(f'Unknown flow method: {self.flow_method}')

        return flow

    def warp_frame(self, src: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """Warp src frame according to flow field."""
        h, w = flow.shape[:2]
        flow_map = flow.copy()
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = x + flow_map[..., 0]
        map_y = y + flow_map[..., 1]
        warped = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
        return warped

    def warp_mask(self, mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """Warp binary mask according to flow field."""
        h, w = flow.shape[:2]
        flow_map = flow.copy()
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = x + flow_map[..., 0]
        map_y = y + flow_map[..., 1]
        warped = cv2.remap(mask.astype(np.float32), map_x, map_y,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=0)
        return (warped > 128).astype(np.uint8) * 255

    def propagate_from_keyframes(self, frames: List[np.ndarray],
                                 inpainted_keyframes: List[np.ndarray],
                                 masks: List[np.ndarray],
                                 keyframe_indices: List[int]
                                 ) -> List[np.ndarray]:
        """
        Propagate inpainted keyframe regions to all frames.
        For each non-keyframe, finds nearest keyframe and warps its
        inpainted regions using optical flow.
        """
        num_frames = len(frames)
        result = [f.copy() for f in frames]
        keyframe_set = set(keyframe_indices)

        # Pre-compute forward and backward flows between consecutive frames
        flows_fwd = {}  # flow from i to i+1
        flows_bwd = {}  # flow from i+1 to i
        for i in range(num_frames - 1):
            flows_fwd[i] = self.compute_flow(frames[i], frames[i + 1])
            flows_bwd[i] = self.compute_flow(frames[i + 1], frames[i])

        # For each keyframe, write its inpainted result directly
        keyframe_map = {}
        for kf_idx, inpainted in zip(keyframe_indices, inpainted_keyframes):
            result[kf_idx] = inpainted
            keyframe_map[kf_idx] = inpainted

        # Propagate from each keyframe outward to neighboring frames
        for kf_idx, inpainted in zip(keyframe_indices, inpainted_keyframes):
            kf_mask = masks[kf_idx]

            # Propagate forward
            current_inpainted = inpainted
            current_mask = kf_mask
            for i in range(kf_idx + 1, num_frames):
                if i in keyframe_set:
                    break  # hit another keyframe
                flow = flows_fwd[i - 1]  # flow from i-1 to i
                warped_inpainted = self.warp_frame(current_inpainted, flow)
                warped_mask = self.warp_mask(current_mask, flow)

                # Blend: use warped inpainted only in warped mask region
                # But exclude areas that are masked in the target frame
                target_mask = masks[i] > 0
                valid_region = (warped_mask > 0) & (~target_mask)
                if valid_region.any():
                    blend = result[i].copy()
                    blend[valid_region] = warped_inpainted[valid_region]
                    result[i] = blend

                current_inpainted = warped_inpainted
                current_mask = warped_mask

            # Propagate backward
            current_inpainted = inpainted
            current_mask = kf_mask
            for i in range(kf_idx - 1, -1, -1):
                if i in keyframe_set:
                    break
                flow = flows_bwd[i]  # flow from i+1 to i
                warped_inpainted = self.warp_frame(current_inpainted, flow)
                warped_mask = self.warp_mask(current_mask, flow)

                target_mask = masks[i] > 0
                valid_region = (warped_mask > 0) & (~target_mask)
                if valid_region.any():
                    blend = result[i].copy()
                    blend[valid_region] = warped_inpainted[valid_region]
                    result[i] = blend

                current_inpainted = warped_inpainted
                current_mask = warped_mask

            if (keyframe_indices.index(kf_idx) + 1) % 5 == 0:
                print(f'[Propagate] keyframe {kf_idx} done')

        return result


# ============================================================
#  Module 4: Edge Smoothing
# ============================================================

class EdgeSmoother:
    """Smooth transitions between inpainted regions and original background."""

    def __init__(self, blend_width: int = 5, blur_sigma: float = 3.0):
        self.blend_width = blend_width
        self.blur_sigma = blur_sigma

    def smooth(self, restored: np.ndarray, original: np.ndarray,
               mask: np.ndarray) -> np.ndarray:
        """
        Alpha-blend the boundary region between restored and original.
        Args:
            restored: inpainted/propagated frame
            original: original frame
            mask: binary mask (255 = inpainted region)
        Returns:
            blended frame
        """
        mask_bool = mask > 0
        if not mask_bool.any():
            return restored

        # Distance transform to create alpha map
        dist = cv2.distanceTransform(
            (~mask_bool).astype(np.uint8), cv2.DIST_L2, 5)
        dist_inv = cv2.distanceTransform(
            mask_bool.astype(np.uint8), cv2.DIST_L2, 5)

        # Alpha: 0 = original, 1 = restored
        alpha = np.ones_like(dist, dtype=np.float32)
        alpha[mask_bool] = 0.0  # start from 0 inside mask

        # Blend zone: where distance < blend_width, transition from 0 to 1
        blend_zone = (dist > 0) & (dist < self.blend_width) & (~mask_bool)
        if blend_zone.any():
            alpha[blend_zone] = np.clip(
                dist[blend_zone] / self.blend_width, 0, 1)

        # Inside mask: alpha = 1 (fully restored)
        alpha[mask_bool] = 1.0

        # Gaussian blur the alpha map for smoother transition
        alpha = cv2.GaussianBlur(alpha, (0, 0), self.blur_sigma)

        # Blend
        alpha_3ch = np.stack([alpha] * 3, axis=-1)
        blended = (restored.astype(np.float32) * alpha_3ch +
                   original.astype(np.float32) * (1 - alpha_3ch))
        return np.clip(blended, 0, 255).astype(np.uint8)


# ============================================================
#  Module 5: Pipeline-4 Orchestrator
# ============================================================

class Pipeline4:
    """Pipeline-4: SAM2 + Diffusion Inpainting."""

    def __init__(self,
                 sam_checkpoint: str = "sam2_hiera_large.pt",
                 sam_cfg: str = "sam2_hiera_l.yaml",
                 sd_model: str = "runwayml/stable-diffusion-inpainting",
                 controlnet_model: Optional[str] = None,
                 keyframe_interval: int = 10,
                 blend_width: int = 5,
                 device: Optional[str] = None,
                 use_sd_fp16: bool = True):
        """
        Args:
            sam_checkpoint: path to SAM2 checkpoint
            sam_cfg: SAM2 model config
            sd_model: Stable Diffusion inpainting model ID
            controlnet_model: optional ControlNet model ID
            keyframe_interval: inpaint every N frames
            blend_width: edge smoothing pixel width
            device: torch device
            use_sd_fp16: use FP16 for SD inference
        """
        self.keyframe_interval = keyframe_interval
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        print(f'[Pipeline-4] Device: {self.device}')
        print('[Pipeline-4] Step 1/4: Loading SAM2...')
        self.sam_generator = SAM2MaskGenerator(
            checkpoint=sam_checkpoint, model_cfg=sam_cfg, device=self.device)

        print('[Pipeline-4] Step 2/4: Loading SD Inpainter...')
        self.sd_inpainter = SDInpainter(
            model_id=sd_model,
            controlnet_id=controlnet_model,
            device=self.device,
            use_fp16=use_sd_fp16,
        )

        print('[Pipeline-4] Step 3/4: Init temporal propagator...')
        self.propagator = TemporalPropagator(flow_method='farneback')

        print('[Pipeline-4] Step 4/4: Init edge smoother...')
        self.smoother = EdgeSmoother(blend_width=blend_width)

    def run(self, input_path: str, output_path: str,
            fps_for_images: float = 30.0,
            sd_prompt: str = "realistic background, high quality, photorealistic",
            sd_negative_prompt: str = "blurry, distorted, low quality, artifacts, people, persons",
            sd_steps: int = 25,
            sd_guidance: float = 7.5,
            sd_strength: float = 1.0,
            save_masks_dir: Optional[str] = None,
            save_frames_dir: Optional[str] = None) -> None:
        """
        Run the full Pipeline-4.

        Args:
            input_path: input video or image directory
            output_path: output video path
            fps_for_images: FPS for image sequence input
            sd_prompt: SD inpainting prompt
            sd_negative_prompt: SD negative prompt
            sd_steps: diffusion steps
            sd_guidance: CFG scale
            sd_strength: inpainting strength
            save_masks_dir: optional directory to save SAM2 masks
        """
        # --- Load frames ---
        print(f'\n[Pipeline-4] Loading: {input_path}')
        frames, fps = read_input_frames(input_path, fps_for_images)
        num_frames = len(frames)
        print(f'[Pipeline-4] {num_frames} frames @ {fps:.2f} FPS')

        # --- Step 1: SAM2 masks ---
        print('\n[Pipeline-4] >>> Stage 1: SAM2 mask generation')
        masks = self.sam_generator.generate_masks(frames, video_source=input_path)

        if save_masks_dir:
            out_dir = Path(save_masks_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, m in enumerate(masks):
                cv2.imwrite(str(out_dir / f'{idx:05d}.png'), m)
            print(f'[Pipeline-4] Saved {len(masks)} masks to {out_dir}')

        # --- Step 2: Select keyframes ---
        print('\n[Pipeline-4] >>> Stage 2: Keyframe inpainting')
        keyframe_indices = list(range(0, num_frames, self.keyframe_interval))
        if keyframe_indices[-1] != num_frames - 1:
            keyframe_indices.append(num_frames - 1)
        keyframe_indices = sorted(set(keyframe_indices))

        keyframes = [frames[i] for i in keyframe_indices]
        keyframe_masks = [masks[i] for i in keyframe_indices]

        print(f'[Pipeline-4] Keyframes: {len(keyframe_indices)}/{num_frames} '
              f'(interval={self.keyframe_interval})')

        # Inpaint keyframes with SD
        inpainted_keyframes = []
        for idx, (kf, km) in enumerate(zip(keyframes, keyframe_masks)):
            kf_idx = keyframe_indices[idx]
            if km.max() > 0:
                print(f'[Pipeline-4] SD inpainting keyframe {kf_idx} ({idx+1}/{len(keyframe_indices)})')
                inpainted = self.sd_inpainter.inpaint(
                    kf, km, prompt=sd_prompt, negative_prompt=sd_negative_prompt,
                    num_inference_steps=sd_steps, guidance_scale=sd_guidance,
                    strength=sd_strength)
            else:
                inpainted = kf.copy()
            inpainted_keyframes.append(inpainted)

        # --- Step 3: Temporal propagation ---
        print('\n[Pipeline-4] >>> Stage 3: Optical flow temporal propagation')
        propagated = self.propagator.propagate_from_keyframes(
            frames, inpainted_keyframes, masks, keyframe_indices)

        # --- Step 4: Edge smoothing ---
        print('\n[Pipeline-4] >>> Stage 4: Edge smoothing')
        output_frames = []
        for i in range(num_frames):
            if masks[i].max() > 0:
                smoothed = self.smoother.smooth(propagated[i], frames[i], masks[i])
            else:
                smoothed = frames[i]
            output_frames.append(smoothed)
            if (i + 1) % 20 == 0 or i == num_frames - 1:
                print(f'[Pipeline-4] smoothed {i+1}/{num_frames}')

        # --- Save frames (optional) ---
        if save_frames_dir:
            out_dir = Path(save_frames_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, f in enumerate(output_frames):
                cv2.imwrite(str(out_dir / f'{idx:05d}.png'), f)
            print(f'[Pipeline-4] Saved {len(output_frames)} restored frames to {out_dir}')

        # --- Write output ---
        print(f'\n[Pipeline-4] Writing: {output_path}')
        write_video(output_path, output_frames, fps)
        print(f'[Pipeline-4] Done! Output: {output_path}')


# ============================================================
#  CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Pipeline-4: SAM2 + Diffusion Inpainting')
    p.add_argument('--input', type=str, required=True,
                   help='Input video or image directory')
    p.add_argument('--output', type=str, required=True,
                   help='Output video path')
    p.add_argument('--fps', type=float, default=30.0,
                   help='FPS for image sequence input')

    # SAM2
    p.add_argument('--sam-checkpoint', type=str,
                   default='sam2_hiera_large.pt',
                   help='SAM2 checkpoint path (download from Meta if missing)')
    p.add_argument('--sam-cfg', type=str, default=None,
                   help='SAM2 model config yaml (auto-resolved if omitted)')
    p.add_argument('--save-masks-dir', type=str, default=None,
                   help='Save SAM2 masks to directory')
    p.add_argument('--save-frames-dir', type=str, default=None,
                   help='Save restored frames to directory for evaluation')

    # SD Inpainting
    p.add_argument('--sd-model', type=str,
                   default='runwayml/stable-diffusion-inpainting',
                   help='SD inpainting model ID')
    p.add_argument('--controlnet-model', type=str, default=None,
                   help='Optional ControlNet model ID')
    p.add_argument('--sd-prompt', type=str,
                   default='realistic background, high quality, photorealistic',
                   help='SD prompt')
    p.add_argument('--sd-negative-prompt', type=str,
                   default='blurry, distorted, low quality, artifacts, people',
                   help='SD negative prompt')
    p.add_argument('--sd-steps', type=int, default=25,
                   help='Diffusion inference steps')
    p.add_argument('--sd-guidance', type=float, default=7.5,
                   help='CFG scale')
    p.add_argument('--sd-strength', type=float, default=1.0,
                   help='Inpainting strength')

    # Pipeline
    p.add_argument('--keyframe-interval', type=int, default=10,
                   help='Inpaint every N frames')
    p.add_argument('--blend-width', type=int, default=5,
                   help='Edge smoothing width')
    p.add_argument('--device', type=str, default=None,
                   help='Device (cuda/cpu)')
    p.add_argument('--no-fp16', action='store_true',
                   help='Disable FP16 for SD')

    return p.parse_args()


def main():
    args = parse_args()
    pipeline = Pipeline4(
        sam_checkpoint=args.sam_checkpoint,
        sam_cfg=args.sam_cfg,
        sd_model=args.sd_model,
        controlnet_model=args.controlnet_model,
        keyframe_interval=args.keyframe_interval,
        blend_width=args.blend_width,
        device=args.device,
        use_sd_fp16=not args.no_fp16,
    )
    pipeline.run(
        input_path=args.input,
        output_path=args.output,
        fps_for_images=args.fps,
        sd_prompt=args.sd_prompt,
        sd_negative_prompt=args.sd_negative_prompt,
        sd_steps=args.sd_steps,
        sd_guidance=args.sd_guidance,
        sd_strength=args.sd_strength,
        save_masks_dir=args.save_masks_dir,
        save_frames_dir=args.save_frames_dir,
    )


if __name__ == '__main__':
    main()
