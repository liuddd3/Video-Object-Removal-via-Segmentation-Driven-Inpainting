"""Generate qualitative comparison figure with real pipeline outputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import cv2
from pathlib import Path

OUTPUT_BASE = Path('../val20_outputs')
DAVIS_ROOT = Path('../DAVIS-2017-trainval-480p/DAVIS')
JPEG_DIR = DAVIS_ROOT / 'JPEGImages' / '480p'
ANNOT_DIR = DAVIS_ROOT / 'Annotations' / '480p'

SEQS = ['blackswan', 'car-roundabout', 'bmx-trees', 'camel', 'parkour']

FRAME_IDX = {
    'blackswan': 25,
    'car-roundabout': 35,
    'bmx-trees': 40,
    'camel': 35,
    'parkour': 50,
}

# Category labels for y-axis
CAT_LABELS = {
    'blackswan': 'Swan',
    'car-roundabout': 'Car',
    'bmx-trees': 'Bike',
    'camel': 'Camel',
    'parkour': 'Person',
}

def load_frame(seq, frame_idx):
    frame_dir = JPEG_DIR / seq
    frames = sorted(frame_dir.glob('*.jpg'))
    if frame_idx >= len(frames):
        frame_idx = len(frames) // 2
    img = cv2.imread(str(frames[frame_idx]))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def load_restored(seq, pipe, frame_idx):
    # Try restored_frames dir first
    restored_dir = OUTPUT_BASE / seq / pipe / 'restored_frames'
    if restored_dir.is_dir():
        frames = sorted(restored_dir.glob('*.png'))
        if frames and frame_idx < len(frames):
            img = cv2.imread(str(frames[frame_idx]))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Try extracting from video
    video_path = OUTPUT_BASE / seq / pipe / 'output.mp4'
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None

def load_mask(seq, pipe, frame_idx):
    mask_dir = OUTPUT_BASE / seq / pipe / 'masks'
    if not mask_dir.is_dir():
        return None
    masks = sorted(mask_dir.glob('*.png'))
    if frame_idx >= len(masks):
        frame_idx = len(masks) // 2
    return cv2.imread(str(masks[frame_idx]), cv2.IMREAD_GRAYSCALE)

def load_gt_mask(seq, frame_idx):
    gt_dir = ANNOT_DIR / seq
    if not gt_dir.is_dir():
        return None
    gts = sorted(gt_dir.glob('*.png'))
    if frame_idx >= len(gts):
        frame_idx = len(gts) // 2
    return cv2.imread(str(gts[frame_idx]), cv2.IMREAD_GRAYSCALE)

def make_mask_overlay(img, mask, color=(255, 0, 0), alpha=0.4):
    """Overlay mask contour on image."""
    if mask is None:
        return img.copy()
    overlay = img.copy()
    if mask.ndim == 3:
        mask = mask.squeeze()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 2)
    return cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

def main():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 8,
        'axes.titlesize': 9,
    })

    # 5 rows x 7 cols: Original | P1 | P2 | P3 | P4 | GT Mask | P3 Mask
    fig, axes = plt.subplots(len(SEQS), 7, figsize=(19, 13.5))
    fig.patch.set_facecolor('white')

    col_labels = ['Original', 'P1 (YOLO+Temp)', 'P2 (SAM2+PP)', 'P3 (SAM3+PP)', 'P4 (SAM2+SD)', 'GT Mask', 'P3 Mask']
    for j, label in enumerate(col_labels):
        axes[0, j].set_title(label, fontsize=9, weight='bold', color='#212121')

    for i, seq in enumerate(SEQS):
        fidx = FRAME_IDX.get(seq, 25)
        cat = CAT_LABELS.get(seq, seq)

        # Original
        orig = load_frame(seq, fidx)
        if orig is not None:
            axes[i, 0].imshow(orig)
        axes[i, 0].set_ylabel(cat, fontsize=10, weight='bold', rotation=0,
                              labelpad=35, va='center')

        # P1-P4 restored frames
        for j, pipe in enumerate(['P1', 'P2', 'P3', 'P4']):
            restored = load_restored(seq, pipe, fidx)
            if restored is not None:
                axes[i, j+1].imshow(restored)

        # GT Mask
        gt = load_gt_mask(seq, fidx)
        if gt is not None:
            axes[i, 5].imshow(gt, cmap='gray')

        # P3 Mask (to show text-prompt detection quality)
        p3_mask = load_mask(seq, 'P3', fidx)
        if p3_mask is not None:
            axes[i, 6].imshow(p3_mask, cmap='gray')

        for j in range(7):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_edgecolor('#E0E0E0')
                spine.set_linewidth(0.5)

    plt.tight_layout(pad=1.5)
    out_path = Path('figures/qualitative_comparison.pdf')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f'Saved {out_path}')

if __name__ == '__main__':
    main()
