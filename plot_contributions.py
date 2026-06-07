import json
import matplotlib.pyplot as plt
import os
import seaborn as sns

# Load metadata
with open('data/processed/combined_metadata.json', 'r') as f:
    data = json.load(f)

datasets = data['datasets']
labels = list(datasets.keys())
values = [info['windows'] for info in datasets.values()]
total_windows = data['total_windows']

# Set style
sns.set_theme(style="whitegrid")
colors = sns.color_palette('pastel')[0:5]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Pie Chart
wedges, texts, autotexts = ax1.pie(values, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
ax1.set_title('Dataset Contribution (Pie Chart)', fontsize=14, fontweight='bold')
for text in texts:
    text.set_fontsize(12)
for autotext in autotexts:
    autotext.set_fontsize(10)

# Bar Chart
bars = ax2.bar(labels, values, color=colors)
ax2.set_title('Dataset Contribution (Bar Chart)', fontsize=14, fontweight='bold')
ax2.set_ylabel('Number of Windows (512 samples each)')
ax2.set_xlabel('Datasets')

# Add exact numbers on bars
for bar in bars:
    height = bar.get_height()
    ax2.annotate(f'{height}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=11)

plt.suptitle(f'Total Windows: {total_windows:,} ({data["total_duration_hours"]:.1f} hours of data)', fontsize=16, fontweight='bold')
plt.tight_layout()

# Save the plot
os.makedirs('evaluation/plots', exist_ok=True)
output_path = 'evaluation/plots/dataset_contribution.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f'Saved graph to {output_path}')
