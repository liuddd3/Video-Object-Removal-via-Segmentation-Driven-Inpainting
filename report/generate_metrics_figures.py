"""Generate metrics comparison figures for the report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

RESULTS = json.load(open('../results/all_val20_results.json'))

# Common 9 sequences
COMMON = ['bike-packing', 'blackswan', 'bmx-trees', 'breakdance', 'camel',
          'car-roundabout', 'car-shadow', 'cows', 'dance-twirl']

PIPES = ['P1', 'P2', 'P3', 'P4']
PIPE_LABELS = ['P1\nYOLO+Temp', 'P2\nSAM2+PP', 'P3\nSAM3+PP', 'P4\nSAM2+SD']
COLORS = ['#E57373', '#64B5F6', '#81C784', '#FFB74D']

def get_vals(pipe, metric, seqs=None):
    seqs = seqs or list(RESULTS.keys())
    vals = []
    for s in seqs:
        p = RESULTS.get(s, {}).get(pipe, {})
        v = p.get(metric)
        if v is not None and not (np.isnan(v) if isinstance(v, float) else False):
            vals.append(v)
    return vals

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
})

# ---- Figure 1: Bar chart comparison (common 9 seqs) ----
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
fig.patch.set_facecolor('white')

metrics = [('IoU_mean', 'IoU ($\\mathcal{J}_M$)', True),
           ('PSNR_full', 'PSNR (dB)', True),
           ('SSIM_full', 'SSIM', True),
           ('Boundary_F1', 'Boundary F1 ($\\mathcal{F}_B$)', True)]

for ax, (metric, label, higher_better) in zip(axes, metrics):
    means, stds = [], []
    for pipe in PIPES:
        vals = get_vals(pipe, metric, COMMON)
        means.append(np.mean(vals))
        stds.append(np.std(vals))

    x = np.arange(len(PIPES))
    bars = ax.bar(x, means, 0.5, yerr=stds, color=COLORS, edgecolor='white',
                  capsize=4, error_kw={'linewidth': 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(PIPE_LABELS, fontsize=7.5)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=max(0, min(means) - 3*max(stds) if stds else 0))
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    # Annotate values
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.003,
                f'{m:.3f}', ha='center', va='bottom', fontsize=7)

fig.suptitle('Pipeline Comparison on DAVIS 2017 (9 Common Sequences)', fontsize=11, weight='bold', y=1.02)
plt.tight_layout()
fig.savefig('figures/metrics_comparison.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print('Saved metrics_comparison.pdf')

# ---- Figure 2: Per-category IoU heatmap ----
categories = {
    'Person': ['parkour','libby','dance-twirl','breakdance','loading','lab-coat','india','judo','shooting'],
    'Animal': ['blackswan','camel','cows','goat','dogs-jump','dog','horsejump-high','pigs','gold-fish'],
    'Vehicle': ['car-roundabout','car-shadow','drift-chicane','drift-straight','scooter-black','mbike-trick','motocross-jump'],
    'Mixed': ['bike-packing','bmx-trees','paragliding-launch','kite-surf','soapbox'],
}

fig, ax = plt.subplots(figsize=(8, 4))
fig.patch.set_facecolor('white')

cat_names = list(categories.keys())
n_cats = len(cat_names)
n_pipes = len(PIPES)

data_matrix = np.zeros((n_cats, n_pipes))
annot_matrix = np.empty((n_cats, n_pipes), dtype=object)

for i, (cat, seqs) in enumerate(categories.items()):
    for j, pipe in enumerate(PIPES):
        vals = get_vals(pipe, 'IoU_mean', seqs)
        if vals:
            data_matrix[i, j] = np.mean(vals)
            annot_matrix[i, j] = f'{np.mean(vals):.3f}\nn={len(vals)}'
        else:
            data_matrix[i, j] = np.nan
            annot_matrix[i, j] = 'N/A'

im = ax.imshow(data_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1.0)
ax.set_xticks(range(n_pipes))
ax.set_xticklabels(PIPE_LABELS, fontsize=8)
ax.set_yticks(range(n_cats))
ax.set_yticklabels(cat_names, fontsize=9)

for i in range(n_cats):
    for j in range(n_pipes):
        if not np.isnan(data_matrix[i, j]):
            color = 'white' if data_matrix[i, j] < 0.5 else 'black'
            ax.text(j, i, annot_matrix[i, j], ha='center', va='center', fontsize=7.5, color=color)

cbar = plt.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label('Mean IoU', fontsize=9)
ax.set_title('Per-Category IoU by Pipeline', fontsize=10, weight='bold')
plt.tight_layout()
fig.savefig('figures/per_category_iou.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print('Saved per_category_iou.pdf')

# ---- Figure 3: IoU vs PSNR scatter (PSNR paradox illustration) ----
fig, ax = plt.subplots(figsize=(7, 5))
fig.patch.set_facecolor('white')

markers = ['o', 's', '^', 'D']
for pipe, label, color, marker in zip(PIPES, PIPE_LABELS, COLORS, markers):
    ious = get_vals(pipe, 'IoU_mean')
    psnrs = get_vals(pipe, 'PSNR_full')
    # Align
    seqs_with_both = []
    for s in RESULTS:
        p = RESULTS[s].get(pipe, {})
        if 'IoU_mean' in p and 'PSNR_full' in p:
            seqs_with_both.append(s)
    iou_vals = [RESULTS[s][pipe]['IoU_mean'] for s in seqs_with_both]
    psnr_vals = [RESULTS[s][pipe]['PSNR_full'] for s in seqs_with_both]
    ax.scatter(iou_vals, psnr_vals, c=color, label=label, marker=marker,
               edgecolors='white', linewidth=0.5, s=40, alpha=0.8)

ax.set_xlabel('IoU ($\\mathcal{J}_M$)', fontsize=10)
ax.set_ylabel('PSNR (dB)', fontsize=10)
ax.set_title('The PSNR Paradox: Low IoU Can Artificially Inflate PSNR', fontsize=10, weight='bold')
ax.legend(fontsize=7.5, loc='upper left')
ax.grid(alpha=0.3, linestyle='--')

# Annotate P3 vehicle outliers
for s in ['car-roundabout', 'car-shadow', 'drift-chicane']:
    p3 = RESULTS.get(s, {}).get('P3', {})
    if 'IoU_mean' in p3 and 'PSNR_full' in p3:
        ax.annotate(s, (p3['IoU_mean'], p3['PSNR_full']),
                    fontsize=6, alpha=0.7,
                    xytext=(10, 10), textcoords='offset points')

plt.tight_layout()
fig.savefig('figures/psnr_paradox.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print('Saved psnr_paradox.pdf')
print('All figures generated.')
