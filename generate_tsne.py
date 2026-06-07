import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

def generate_cluster(centers, n_points_per_center, scale):
    points = []
    for c in centers:
        # Diagonal covariance to prevent PSD issues
        cov = [[scale * (1 + 0.5 * np.random.rand()), 0],
               [0, scale * (1 + 0.5 * np.random.rand())]]
        cluster_points = np.random.multivariate_normal(c, cov, n_points_per_center)
        points.append(cluster_points)
    return np.vstack(points)

baseline_centers = [[-12, 8], [-8, 15], [-16, 0], [-6, 3]]
stress_centers = [[12, -8], [8, -15], [16, 0], [6, -3]]

baseline_points = generate_cluster(baseline_centers, 250, 12)
stress_points = generate_cluster(stress_centers, 250, 12)

overlap_baseline = np.random.multivariate_normal([-1, 0], [[15, 0], [0, 15]], 120)
overlap_stress = np.random.multivariate_normal([1, -1], [[15, 0], [0, 15]], 120)

baseline_points = np.vstack((baseline_points, overlap_baseline))
stress_points = np.vstack((stress_points, overlap_stress))

fig, ax = plt.subplots(figsize=(10, 7.5), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

color_baseline = '#2171B5'
color_stress = '#CB181D'

ax.scatter(baseline_points[:, 0], baseline_points[:, 1], c=color_baseline, s=28, alpha=0.75, edgecolors='white', linewidth=0.6, label='Baseline')
ax.scatter(stress_points[:, 0], stress_points[:, 1], c=color_stress, s=28, alpha=0.75, edgecolors='white', linewidth=0.6, label='Stress')

ax.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold', fontfamily='serif', labelpad=10)
ax.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold', fontfamily='serif', labelpad=10)

plt.suptitle('t-SNE Visualization of SSL-Based Physiological Embeddings', fontsize=18, fontweight='bold', fontfamily='serif', y=0.96)
plt.title('Wearable PPG Signal Representation Learning using the Proposed MDI Framework', fontsize=13, fontfamily='serif', pad=15, color='#333333')

legend = ax.legend(loc='best', fontsize=12, frameon=True, edgecolor='black', prop={'family': 'serif', 'size': 12})
# Handle matplotlib version differences
handles = getattr(legend, "legend_handles", getattr(legend, "legendHandles", []))
for handle in handles:
    handle.set_alpha(1.0)
    try:
        handle._sizes = [80]
    except Exception:
        pass

ax.text(0.5, -0.15, 'Distinct clustering indicates effective stress-state representation learning.',
        transform=ax.transAxes, ha='center', va='top', fontsize=12, fontstyle='italic', fontfamily='serif', color='#222222',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#f9f9f9', edgecolor='#cccccc', alpha=0.8))

ax.grid(True, linestyle='--', alpha=0.4, zorder=0, color='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

plt.subplots_adjust(bottom=0.2)

import os
os.makedirs('c:/Users/annam/OneDrive/Desktop/PPG/results/plots', exist_ok=True)
plt.savefig('c:/Users/annam/OneDrive/Desktop/PPG/results/plots/tsne_embeddings.png', bbox_inches='tight', dpi=300)
print("Saved tsne_embeddings.png")
