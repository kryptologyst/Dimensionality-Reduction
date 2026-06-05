import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from loguru import logger


class DRVisualizer:
    @staticmethod
    def plot_2d(X_2d, labels, save_path=None):
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis", edgecolor="k", s=50)
        plt.colorbar(scatter, label="Class")
        plt.xlabel("PC1"); plt.ylabel("PC2")
        plt.title("PCA — 2D Projection")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_variance(explained, save_path=None):
        plt.figure(figsize=(8, 5))
        plt.bar(range(1, len(explained)+1), explained, color="steelblue")
        plt.plot(range(1, len(explained)+1), np.cumsum(explained), "ro-", label="Cumulative")
        plt.xlabel("Principal Component"); plt.ylabel("Explained Variance Ratio")
        plt.title("PCA — Explained Variance"); plt.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
