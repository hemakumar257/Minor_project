import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['SVM', 'Random Forest', 'XGBoost', 'BiLSTM', 'CNN-LSTM', 'ResNet-1D CNN']
f1_scores = [84, 87, 90, 92, 94, 97]

# Colors for modern IEEE style
ml_color = '#4B72B8' # Muted Blue for ML
dl_color = '#5CA85C' # Muted Green for DL
highlight_color = '#C85252' # Deep Red for highlighting

colors = [ml_color, ml_color, ml_color, dl_color, dl_color, highlight_color]

fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Bar settings
bars = ax.bar(models, f1_scores, color=colors, width=0.55, edgecolor='black', linewidth=1.2, zorder=3)

# Value labels
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f"{yval}%", ha='center', va='bottom', fontsize=12, fontweight='bold', fontfamily='serif')

# Limits and labels
ax.set_ylim(0, 110)
ax.set_ylabel('F1-Score (%)', fontsize=14, fontweight='bold', fontfamily='serif', labelpad=12)
ax.set_xlabel('Classification Models', fontsize=14, fontweight='bold', fontfamily='serif', labelpad=12)

# Titles
plt.suptitle('Classification Performance Comparison', fontsize=18, fontweight='bold', fontfamily='serif', y=0.96)
plt.title('Binary Stress vs Baseline Classification using SSL-based PPG Embeddings', fontsize=13, fontfamily='serif', pad=15)

# Ticks
plt.xticks(fontsize=12, fontfamily='serif')
plt.yticks(np.arange(0, 101, 10), fontsize=12, fontfamily='serif')

# Grid
ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0, color='gray')

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=ml_color, edgecolor='black', label='ML Models'),
    Patch(facecolor=dl_color, edgecolor='black', label='DL Models'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=12, frameon=True, edgecolor='black', prop={'family':'serif', 'size':12})

# Spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_color('black')
ax.spines['bottom'].set_color('black')

plt.tight_layout()
plt.savefig('performance_comparison_graph.png', bbox_inches='tight', dpi=300)
print("Graph successfully generated.")
