# src/visualization.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Get degrees of all nodes directly from the Graph object
def plot_degree_distribution(G):

    degrees = [G.degree(u) for u in G.iterNodes()]

    # Count the frequency of each degree
    unique_degrees, counts = np.unique(degrees, return_counts=True)

    # 3. Plot using a Log-Log scale
    plt.figure(figsize=(10, 6))
    plt.bar(unique_degrees, counts, width=0.8, color='royalblue', edgecolor='black', alpha=0.7)

    plt.yscale('log')

    plt.title("Degree Distribution (Log-Log Scale)", fontsize=14)
    plt.xlabel("Degree (k)", fontsize=12)
    plt.ylabel("Frequency P(k)", fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)

    plt.show()



def plot_class_distribution(y, title="Class Distribution"):

    ordered_counts_pre = y.value_counts().reindex([-1, 1])
    colors = ['#e74c3c', '#2ecc71']

    print("Before SMOTE:\n", ordered_counts_pre)

    plt.bar([0, 1], ordered_counts_pre.values, color=colors)
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title(title)
    plt.xticks([0, 1], ['Foe sign', 'Friend sign'])
    plt.show()


def plot_kfold(cv, X, y, ax, n_splits, xlim_max=100):
    """
    Plots the indices for a cross-validation object.

    Parameters:
    cv: Cross-validation object
    X: Feature set
    y: Target variable
    ax: Matplotlib axis object
    n_splits: Number of folds in the cross-validation
    xlim_max: Maximum limit for the x-axis
    """

    # Set color map for the plot
    cmap_cv = plt.cm.coolwarm
    cv_split = cv.split(X=X, y=y)

    for i_split, (train_idx, test_idx) in enumerate(cv_split):
        # Create an array of NaNs and fill in training/testing indices
        indices = np.full(len(X), np.nan)
        indices[test_idx], indices[train_idx] = 1, 0

        # Plot the training and testing indices
        ax_x = range(len(indices))
        ax_y = [i_split + 0.5] * len(indices)
        ax.scatter(ax_x, ax_y, c=indices, marker="_",
                   lw=10, cmap=cmap_cv, vmin=-0.2, vmax=1.2)

    # Set y-ticks and labels
    y_ticks = np.arange(n_splits) + 0.5
    ax.set(yticks=y_ticks, yticklabels=range(n_splits),
           xlabel="X index", ylabel="Fold",
           ylim=[n_splits, -0.2], xlim=[0, xlim_max])

    # Set plot title and create legend
    ax.set_title("KFold", fontsize=14)
    legend_patches = [Patch(color=cmap_cv(0.8), label="Testing set"),
                      Patch(color=cmap_cv(0.02), label="Training set")]
    ax.legend(handles=legend_patches, loc=(1.03, 0.8))


def plot_roc_curve(plt, roc_data, title):
    for name, roc in roc_data.items():
        plt.plot(
            roc["fpr"],
            roc["tpr"],
            label=f"{name} (AUC = {roc['auc']:.3f})"
        )

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title +" Cross-Validated ROC Curves")
    plt.legend()