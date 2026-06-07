import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Derived from metrics: Accuracy: 0.9699, Precision: 0.97, Recall: 0.97, Total: 7069
cm = np.array([[3427, 107],
               [106, 3429]])

plt.figure(figsize=(6, 5), dpi=300)
sns.set_style("whitegrid")
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 14})
plt.title("Confusion Matrix (ResNet-1D CNN)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Predicted", fontsize=12, fontweight='bold')
plt.ylabel("Actual", fontsize=12, fontweight='bold')

# Adjust ticks
plt.xticks([0.5, 1.5], ['0', '1'], fontsize=12)
plt.yticks([0.5, 1.5], ['0', '1'], fontsize=12, rotation=0)

plt.tight_layout()
plt.savefig("c:/Users/annam/OneDrive/Desktop/PPG/results/plots/resnet1d_confusion_matrix.png", dpi=300)
print("Saved resnet1d_confusion_matrix.png")
