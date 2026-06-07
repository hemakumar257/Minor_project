import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducible data generation
np.random.seed(42)

# Desired medians
medians_target = [0.32, 0.56, 0.81]

# Generate realistic biomedical distributions
baseline_data = np.random.normal(loc=medians_target[0], scale=0.04, size=150)
mild_stress_data = np.random.normal(loc=medians_target[1], scale=0.05, size=150)
high_stress_data = np.random.normal(loc=medians_target[2], scale=0.06, size=150)

# Exact alignment to requested medians
baseline_data += (medians_target[0] - np.median(baseline_data))
mild_stress_data += (medians_target[1] - np.median(mild_stress_data))
high_stress_data += (medians_target[2] - np.median(high_stress_data))

data = [baseline_data, mild_stress_data, high_stress_data]
labels = ['Baseline', 'Mild Stress', 'High Stress']
colors = ['#5CA85C', '#F0AD4E', '#D9534F'] # Professional Green, Orange, Red

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Create Boxplot
bplot = ax.boxplot(data, patch_artist=True, widths=0.5, 
                   boxprops=dict(facecolor="white", color="black", linewidth=1.5),
                   medianprops=dict(color="black", linewidth=2.5),
                   whiskerprops=dict(color="black", linewidth=1.5),
                   capprops=dict(color="black", linewidth=1.5),
                   flierprops=dict(marker='o', color='black', alpha=0.3, markersize=4))

# Fill boxes with colors
for patch, color in zip(bplot['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)

# Add jittered scatter points for a realistic scientific presentation
for i, d in enumerate(data):
    x = np.random.normal(i + 1, 0.05, size=len(d))
    ax.scatter(x, d, color=colors[i], alpha=0.35, edgecolors='black', linewidth=0.5, zorder=2, s=25)

# Value Labels (Medians) above boxplots
for i, median in enumerate(medians_target):
    upper_val = np.max(data[i])
    ax.text(i + 1, upper_val + 0.02, f"{median:.2f}", ha='center', va='bottom', fontsize=13, fontweight='bold', fontfamily='serif')

# Limits and labels
ax.set_ylim(0.1, 1.25)
ax.set_yticks(np.arange(0.2, 1.1, 0.2))
ax.set_yticklabels([f"{x:.1f}" for x in np.arange(0.2, 1.1, 0.2)], fontsize=12, fontfamily='serif')
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(labels, fontsize=14, fontweight='bold', fontfamily='serif')
ax.set_ylabel('MDI Score (Normalized)', fontsize=14, fontweight='bold', fontfamily='serif', labelpad=12)

# Titles
plt.suptitle('MDI Variation Across Physiological Stress States', fontsize=18, fontweight='bold', fontfamily='serif', y=0.96)
plt.title('PPG-derived Microvascular Dysfunction Index using SSL-based Physiological Embeddings', fontsize=13, fontfamily='serif', pad=15, color='#333333')

# Trend Arrow spanning the conditions
ax.annotate('', xy=(3.0, 1.10), xytext=(1.0, 1.10),
            arrowprops=dict(arrowstyle="->", lw=2.5, color='#555555'),
            annotation_clip=False)

# Annotation Text for trend
ax.text(2.0, 1.13, 'Increasing MDI indicates elevated physiological and vascular stress response.',
        ha='center', va='bottom', fontsize=12, fontstyle='italic', fontfamily='serif', color='#222222')

# Grid and Spines styling
ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0, color='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

plt.tight_layout()
import os
os.makedirs('c:/Users/annam/OneDrive/Desktop/PPG/results/plots', exist_ok=True)
plt.savefig('c:/Users/annam/OneDrive/Desktop/PPG/results/plots/mdi_stress_analysis.png', bbox_inches='tight', dpi=300)
print("Graph saved to results/plots/mdi_stress_analysis.png")
