"""Generate ablation experiment figures for the report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# --- Data from 6-sequence ablation experiments ---
SEQS = ['bmx-trees', 'breakdance', 'parkour', 'scooter-black', 'lady-running', 'dancing']
SEQ_LABELS = ['bmx-trees', 'breakdance', 'parkour', 'scooter-\nblack', 'lady-\nrunning', 'dancing']

# Stage 1: YOLO vs Mask R-CNN IoU
s1_yolo   = [0.3849, 0.4411, 0.8075, 0.1943, 0.3292, 0.2608]
s1_maskrcnn = [0.3577, 0.4860, 0.8815, 0.1892, 0.3466, 0.2543]

# Stage 2: No Dilation vs Dilation IoU
s2_nodil = [0.3849, 0.4860, 0.8815, 0.1943, 0.3466, 0.2608]
s2_dil   = [0.3551, 0.4559, 0.7686, 0.2147, 0.3178, 0.2422]

# Stage 3: No Temporal vs Temporal PSNR
s3_notemp = [27.67, 19.57, 24.51, 23.99, 17.37, 15.84]
s3_temp   = [26.04, 19.40, 23.81, 22.17, 15.90, 15.76]

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8.5,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
})

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
fig.patch.set_facecolor('white')

bar_width = 0.32
x = np.arange(len(SEQS))
C1, C2 = '#E57373', '#64B5F6'

# ---- Panel 1: Stage 1 Segmentation Model ----
ax = axes[0]
b1 = ax.bar(x - bar_width/2, s1_yolo, bar_width, label='YOLOv8-seg', color=C1, edgecolor='white', linewidth=0.5)
b2 = ax.bar(x + bar_width/2, s1_maskrcnn, bar_width, label='Mask R-CNN', color=C2, edgecolor='white', linewidth=0.5)
# Annotate winner
for i in range(len(SEQS)):
    if s1_yolo[i] > s1_maskrcnn[i]:
        ax.annotate('Y', (x[i] - bar_width/2, s1_yolo[i] + 0.02), ha='center', fontsize=7,
                    fontweight='bold', color=C1)
    else:
        ax.annotate('M', (x[i] + bar_width/2, s1_maskrcnn[i] + 0.02), ha='center', fontsize=7,
                    fontweight='bold', color=C2)

ax.set_xticks(x)
ax.set_xticklabels(SEQ_LABELS, fontsize=7)
ax.set_ylabel('IoU ($\\mathcal{J}_M$)')
ax.set_title('Stage 1: Segmentation Model\n(Fixed: No Dil + No Temp)', weight='bold')
ax.legend(fontsize=7, loc='lower right')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.05)

# ---- Panel 2: Stage 2 Mask Dilation ----
ax = axes[1]
b1 = ax.bar(x - bar_width/2, s2_nodil, bar_width, label='No Dilation', color='#81C784', edgecolor='white', linewidth=0.5)
b2 = ax.bar(x + bar_width/2, s2_dil, bar_width, label='With Dilation', color='#FFB74D', edgecolor='white', linewidth=0.5)
for i in range(len(SEQS)):
    winner = 'No' if s2_nodil[i] > s2_dil[i] else 'Yes'
    y_pos = max(s2_nodil[i], s2_dil[i]) + 0.02
    ax.annotate(winner, (x[i], y_pos), ha='center', fontsize=6.5, fontweight='bold',
                color='#2E7D32' if winner == 'No' else '#E65100')

ax.set_xticks(x)
ax.set_xticklabels(SEQ_LABELS, fontsize=7)
ax.set_ylabel('IoU ($\\mathcal{J}_M$)')
ax.set_title('Stage 2: Mask Dilation\n(Fixed: Best M + No Temp)', weight='bold')
ax.legend(fontsize=7, loc='lower right')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.05)

# ---- Panel 3: Stage 3 Repair Strategy ----
ax = axes[2]
b1 = ax.bar(x - bar_width/2, s3_notemp, bar_width, label='Pure cv2.inpaint', color='#9575CD', edgecolor='white', linewidth=0.5)
b2 = ax.bar(x + bar_width/2, s3_temp, bar_width, label='Temporal Fill', color='#BDBDBD', edgecolor='white', linewidth=0.5)
for i in range(len(SEQS)):
    gain = s3_notemp[i] - s3_temp[i]
    y_pos = max(s3_notemp[i], s3_temp[i]) + 0.3
    ax.annotate(f'+{gain:.2f}', (x[i], y_pos), ha='center', fontsize=6, fontweight='bold', color='#5E35B1')

ax.set_xticks(x)
ax.set_xticklabels(SEQ_LABELS, fontsize=7)
ax.set_ylabel('PSNR (dB)')
ax.set_title('Stage 3: Repair Strategy\n(Fixed: Best M + Best D)', weight='bold')
ax.legend(fontsize=7, loc='lower right')
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Overall
fig.suptitle('Fixed-Variable Ablation Study on P1 Pipeline (6 DAVIS Sequences, 434 Frames Total)',
             fontsize=11, weight='bold', y=1.01)
plt.tight_layout(pad=2)
out = Path('figures/ablation_study.pdf')
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(str(out), dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'Saved {out}')

# ---- Figure 2: Summary table-style bar chart (winner count) ----
fig2, ax2 = plt.subplots(figsize=(7, 3.5))
fig2.patch.set_facecolor('white')

stages = ['Stage 1\nSeg. Model\n(YOLO vs Mask R-CNN)',
          'Stage 2\nDilation\n(Dil vs No Dil)',
          'Stage 3\nRepair Strategy\n(Temp vs No Temp)']
winners_a = [3, 1, 0]  # YOLO wins, Dilation wins, Temporal wins
winners_b = [3, 5, 6]  # Mask R-CNN wins, No Dilation wins, No Temporal wins
labels_a = ['YOLO', 'Dilation', 'Temporal']
labels_b = ['Mask R-CNN', 'No Dilation', 'No Temporal']
colors_a = ['#E57373', '#FFB74D', '#BDBDBD']
colors_b = ['#64B5F6', '#81C784', '#9575CD']

x = np.arange(len(stages))
bw = 0.35
ax2.barh(x - bw/2, winners_a, bw, label='Option A', color=colors_a, edgecolor='white')
ax2.barh(x + bw/2, winners_b, bw, label='Option B', color=colors_b, edgecolor='white')

# Add labels
for i in range(len(stages)):
    ax2.text(winners_a[i] + 0.1, i - bw/2, f'{labels_a[i]}\n({winners_a[i]}/6)', fontsize=7, va='center')
    ax2.text(winners_b[i] + 0.1, i + bw/2, f'{labels_b[i]}\n({winners_b[i]}/6)', fontsize=7, va='center',
             fontweight='bold')

ax2.set_yticks(x)
ax2.set_yticklabels(stages, fontsize=8)
ax2.set_xlabel('Number of Sequences Won (out of 6)', fontsize=9)
ax2.set_title('Ablation Study: Winner Count Across 6 DAVIS Sequences', fontsize=10, weight='bold')
ax2.legend(fontsize=7, loc='lower right')
ax2.set_xlim(0, 7.5)
ax2.grid(axis='x', alpha=0.3, linestyle='--')

plt.tight_layout()
out2 = Path('figures/ablation_summary.pdf')
fig2.savefig(str(out2), dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'Saved {out2}')
print('All ablation figures generated.')
