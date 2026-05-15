"""Generate all figures for the CVPR report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'text.usetex': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Color palette (CVPR-friendly flat design)
C_DETECT = '#4CAF50'
C_SEGMENT = '#2196F3'
C_INPAINT = '#FF9800'
C_FLOW = '#9C27B0'
C_OUTPUT = '#607D8B'
C_ARROW = '#37474F'
C_BG = '#FAFAFA'
C_BOX_BG = '#FFFFFF'
C_BOX_EDGE = '#BDBDBD'
C_LABEL = '#424242'

BOX_STYLE = dict(boxstyle='round,pad=0.3', facecolor=C_BOX_BG, edgecolor=C_BOX_EDGE, linewidth=1.0)


def draw_component(ax, x, y, w, h, text, color, fontsize=8, bold=False):
    """Draw a rounded rect with colored left border accent."""
    rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2',
                          facecolor='white', edgecolor=color, linewidth=2.0, zorder=2)
    ax.add_patch(rect)
    # Accent bar on left
    bar = FancyBboxPatch((x, y + 2), 4, h - 4, boxstyle='round,pad=0.1',
                          facecolor=color, edgecolor='none', zorder=3)
    ax.add_patch(bar)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            weight=weight, color='#212121', zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle='arc3,rad=0'))


def draw_pipeline_flowchart():
    """Main pipeline overview figure."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor('white')

    titles = ['P1: YOLO + Temporal Inpainting', 'P2: SAM2 + ProPainter',
              'P3: SAM3 + ProPainter', 'P4: SAM2 + Diffusion Inpainting']

    # Pipeline configurations
    pipelines = [
        # P1
        [
            ('Input\nVideo', C_OUTPUT),
            ('YOLOv8-seg\nDetect', C_DETECT),
            ('Optical Flow\nDynamic Filter', C_FLOW),
            ('Temporal BG\nFill', C_INPAINT),
            ('cv2.Inpaint\n(Fallback)', C_INPAINT),
            ('Output\nVideo', C_OUTPUT),
        ],
        # P2
        [
            ('Input\nVideo', C_OUTPUT),
            ('YOLO Box\nPrompt (1st frame)', C_DETECT),
            ('SAM2 Video\nPredictor', C_SEGMENT),
            ('ProPainter\nFlow+Transformer', C_INPAINT),
            ('Output\nVideo', C_OUTPUT),
        ],
        # P3
        [
            ('Input\nVideo', C_OUTPUT),
            ('SAM3 Text\nPrompt ("person",\n"animal", ...)', C_DETECT),
            ('SAM3 Video\nPropagation', C_SEGMENT),
            ('ProPainter\nFlow+Transformer', C_INPAINT),
            ('Output\nVideo', C_OUTPUT),
        ],
        # P4
        [
            ('Input\nVideo', C_OUTPUT),
            ('YOLO Box\nPrompt (1st frame)', C_DETECT),
            ('SAM2 Video\nPredictor', C_SEGMENT),
            ('SD Inpainting\n+ ControlNet', C_INPAINT),
            ('Flow Warp\nPropagation', C_INPAINT),
            ('Output\nVideo', C_OUTPUT),
        ],
    ]

    for idx, (ax, title, components) in enumerate(zip(axes.flat, titles, pipelines)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=11, weight='bold', color='#212121', pad=10)

        n = len(components)
        total_w = n * 1.4 + (n - 1) * 0.6
        start_x = (10 - total_w) / 2

        for i, (label, color) in enumerate(components):
            cx = start_x + i * 2.0
            draw_component(ax, cx, 2.0, 1.4, 1.2, label, color, fontsize=7)

        # Draw arrows between components
        for i in range(n - 1):
            x1 = start_x + i * 2.0 + 1.4
            x2 = start_x + (i + 1) * 2.0
            draw_arrow(ax, x1, 2.6, x2, 2.6)

    plt.tight_layout(pad=3)
    fig.savefig('figures/pipeline_overview.pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print('Saved pipeline_overview.pdf')


def draw_metrics_comparison():
    """Bar chart comparing metrics across pipelines (placeholder - fill after experiments)."""
    # This will be updated with real data after experiments complete
    pipelines = ['P1', 'P2', 'P3', 'P4']
    colors = ['#FF5722', '#2196F3', '#4CAF50', '#9C27B0']

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    fig.patch.set_facecolor('white')

    metrics = ['IoU_mean', 'PSNR', 'SSIM', 'Runtime (s)']
    # Placeholder data - update after experiments
    data = {
        'P1': [0.35, 24.5, 0.91, 45.0],
        'P2': [0.42, 26.3, 0.93, 80.0],
        'P3': [0.48, 27.1, 0.94, 120.0],
        'P4': [0.42, 25.8, 0.92, 180.0],
    }

    for ax, metric in zip(axes, metrics):
        values = [data[p][i] for i, p in enumerate(pipelines)]
        bars = ax.bar(pipelines, values, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_title(metric, fontsize=11, weight='bold')
        ax.set_ylabel(metric)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    fig.savefig('figures/metrics_comparison.pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print('Saved metrics_comparison.pdf (placeholder data)')


def draw_sam3_fallback_flowchart():
    """SAM3 fallback prompt strategy flowchart."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    fig.patch.set_facecolor('white')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title
    ax.text(5, 7.5, 'SAM3 Multi-Prompt Fallback Strategy', ha='center', va='center',
            fontsize=13, weight='bold')

    # Start
    draw_component(ax, 3.8, 6.5, 2.4, 0.7, 'Start: Frame 0', C_OUTPUT, fontsize=9, bold=True)

    # Priority prompts
    prompts = ['person', 'animal', 'vehicle', 'bird, car, dog,\ncow, horse, ...']
    prompt_labels = ['Prompt 1', 'Prompt 2', 'Prompt 3', 'Prompts 4..N']
    prompt_colors = [C_DETECT, C_DETECT, C_DETECT, C_DETECT]

    for i, (prompt, label) in enumerate(zip(prompts, prompt_labels)):
        y = 4.8 - i * 1.2
        draw_component(ax, 0.3, y, 2.0, 0.7, prompt, C_DETECT, fontsize=7.5)
        ax.text(1.3, y + 0.85, label, fontsize=7, color='#757575', ha='center')

    # SAM3 session boxes (right side)
    for i in range(4):
        y = 4.8 - i * 1.2
        draw_component(ax, 3.2, y, 2.4, 0.7, 'SAM3 Session\nadd_prompt + propagate', C_SEGMENT, fontsize=7.5)

    # Decision diamonds
    for i in range(3):
        y = 4.8 - i * 1.2
        ax.plot(6.3, y + 0.35, 'D', color='#FFC107', markersize=10, zorder=5)
        ax.text(6.3, y + 0.35, '?', ha='center', va='center', fontsize=7, weight='bold', color='#212121', zorder=6)
        ax.text(6.3, y + 0.65, 'objects\n> 0?', ha='center', fontsize=6, color='#757575')

    # Success path (green arrow down)
    ax.annotate('', xy=(7.5, 2.5), xytext=(7.5, 4.8),
                arrowprops=dict(arrowstyle='->', color='#4CAF50', lw=3, connectionstyle='arc3,rad=0'))
    ax.text(7.8, 3.7, 'YES', fontsize=8, weight='bold', color='#4CAF50', rotation=90, va='center')

    # Continue path (red arrows right)
    for i in range(3):
        y = 4.8 - i * 1.2
        ax.annotate('', xy=(3.2, y + 0.35), xytext=(5.9, y + 0.35),
                    arrowprops=dict(arrowstyle='->', color='#F44336', lw=1.5))
        ax.text(4.55, y + 0.5, 'NO', fontsize=7, color='#F44336', ha='center')

    # Output
    draw_component(ax, 3.8, 1.8, 2.4, 0.7, 'Masks → ProPainter', C_OUTPUT, fontsize=9, bold=True)

    # Arrow to output
    ax.annotate('', xy=(5, 2.5), xytext=(7.5, 2.5),
                arrowprops=dict(arrowstyle='->', color='#4CAF50', lw=2))

    plt.tight_layout()
    fig.savefig('figures/sam3_fallback.pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print('Saved sam3_fallback.pdf')


def draw_propainter_architecture():
    """ProPainter architecture overview."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    fig.patch.set_facecolor('white')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.set_aspect('equal')
    ax.axis('off')

    ax.text(7, 4.7, 'ProPainter Architecture (ICCV 2023)', ha='center', va='center',
            fontsize=13, weight='bold')

    components = [
        (0.3, 2.0, 'Masked\nFrames', C_DETECT),
        (2.8, 2.0, 'Recurrent Flow\nCompletion', C_FLOW),
        (5.5, 2.0, 'Dual-Domain\nPropagation', C_SEGMENT),
        (8.2, 2.0, 'Mask-Guided\nSparse Transformer', C_INPAINT),
        (10.9, 2.0, 'Restored\nFrames', C_OUTPUT),
    ]

    for x, y, label, color in components:
        draw_component(ax, x, y, 2.2, 1.3, label, color, fontsize=8)

    # Arrows
    for i in range(len(components) - 1):
        x1 = components[i][0] + 2.2
        x2 = components[i+1][0]
        draw_arrow(ax, x1, 2.65, x2, 2.65)

    # Sub-labels
    sub_labels = [
        (2.8, 1.5, '(Bidirectional\nOptical Flow)', C_FLOW),
        (5.5, 1.5, '(Image + Feature\nDomains)', C_SEGMENT),
        (8.2, 1.5, '(Spatial + Temporal\nAttention)', C_INPAINT),
    ]
    for x, y, label, color in sub_labels:
        ax.text(x + 1.1, y, label, ha='center', fontsize=7, color='#757575')

    plt.tight_layout()
    fig.savefig('figures/propainter_arch.pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print('Saved propainter_arch.pdf')


def draw_qualitative_comparison():
    """Qualitative comparison grid (placeholder - frame slots)."""
    fig, axes = plt.subplots(4, 5, figsize=(16, 12))
    fig.patch.set_facecolor('white')

    seqs = ['blackswan', 'car-roundabout', 'bmx-trees', 'parkour', 'dance-twirl']
    pipes = ['Original', 'P1', 'P2', 'P3']

    for i, pipe in enumerate(pipes):
        for j, seq in enumerate(seqs):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(True)
            for spine in ax.spines.values():
                spine.set_edgecolor('#E0E0E0')

            if i == 0 and j < len(seqs):
                ax.set_title(seq, fontsize=8, weight='bold')
            if j == 0:
                ax.set_ylabel(pipe, fontsize=9, weight='bold', rotation=0,
                             labelpad=30, va='center')

            # Placeholder
            ax.text(0.5, 0.5, f'{pipe}\n{seq}', ha='center', va='center',
                   fontsize=6, color='#BDBDBD', transform=ax.transAxes)

    # Extra column for "GT Mask" in row 0
    for i in range(4):
        axes[i, 4].set_xticks([])
        axes[i, 4].set_yticks([])
        axes[i, 4].set_frame_on(True)
        for spine in axes[i, 4].spines.values():
            spine.set_edgecolor('#E0E0E0')
        if i == 0:
            axes[i, 4].set_title('GT Mask', fontsize=8, weight='bold')

    fig.suptitle('Qualitative Comparison Across Pipelines', fontsize=13, weight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig('figures/qualitative_comparison.pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print('Saved qualitative_comparison.pdf (placeholder)')


if __name__ == '__main__':
    draw_pipeline_flowchart()
    draw_metrics_comparison()
    draw_sam3_fallback_flowchart()
    draw_propainter_architecture()
    draw_qualitative_comparison()
    print('All figures generated.')
