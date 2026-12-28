"""t-SNE plots of per-sample feature vectors, coloured by INSTED class."""
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

label_map = {
    0: "Healthy",
    1: "Aneurysm",
    2: "Stenosis",
}

class_style_map = {
    0: {"marker": "o"},  # healthy: circle
    1: {"marker": "D"},  # aneurysm: diamond
    2: {"marker": "^"},  # stenosis: triangle
}

# Times-like serif text as in the manuscript templates (Liberation Serif has the metrics of Times New Roman; the first
# installed family of the list is used), with matching math, embedded as TrueType (Type 42) instead of matplotlib's Type 3.
MANUSCRIPT_FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def plot_tsne_on_features(
    X: np.ndarray,
    labels=None,
    title: str = "t-SNE",
    outpath: str = "tsne.pdf",
    random_state: int = 42,
    perplexity: float = 30.0,
    max_iter: int = 1000,
    figsize=(7, 6),
    s: float = 45.0,
    alpha: float = 1.0,
    metric="euclidean",
    early_exaggeration: float = 12.0,
):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N,D). Got {X.shape}.")
    N = X.shape[0]
    if labels is not None and len(labels) != N:
        raise ValueError(f"labels length must be N={N}, got {len(labels)}.")

    if perplexity >= N:
        raise ValueError(f"Perplexity must be less than number of samples (N={N}). Got {perplexity}.")

    tsne = TSNE(
        n_components=2,
        random_state=random_state,
        perplexity=perplexity,
        max_iter=max_iter,
        init="pca",
        learning_rate="auto",
        metric=metric,
        early_exaggeration=early_exaggeration,
    )
    Y = tsne.fit_transform(X)

    with plt.rc_context(MANUSCRIPT_FONT):
        fig, ax = plt.subplots(figsize=figsize)
        if labels is None:
            ax.scatter(Y[:, 0], Y[:, 1], s=s, alpha=alpha)
        else:
            lab = np.asarray(labels)
            tab10 = plt.get_cmap("tab10")
            for u in np.unique(lab):
                idx = lab == u
                style = class_style_map.get(int(u), {"marker": "o"})
                color = "#0094CD" if int(u) == 0 else tab10(int(u) % 10)
                ax.scatter(
                    Y[idx, 0],
                    Y[idx, 1],
                    s=s,
                    alpha=alpha,
                    color=color,
                    marker=style["marker"],
                    label=label_map.get(int(u), str(u)),
                )
            ax.legend(frameon=True, fontsize=13.5, loc="lower left")

        ax.set_title(title, fontsize=18)
        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
        fig.tight_layout()
        fig.savefig(outpath, dpi=200)
        plt.close(fig)
    print(f"[saved] {outpath}")
    return Y


def plot_viz(
    dense_features,
    labels,
    outdir,
    title_postfix,
    dense_tsne_perplexity: float = 30.0,
):
    """t-SNE (cosine) of the flattened dense features (N, D) -> <outdir>/tsne_on_dense_features.pdf."""
    os.makedirs(outdir, exist_ok=True)

    if dense_features.ndim != 2:
        raise ValueError(f"dense_features must stack to (N, 80x80x104x2). Got shape {dense_features.shape}.")
    N = dense_features.shape[0]
    X_dense = dense_features.reshape(N, -1).astype(np.float32)
    if min(X_dense.shape) < 15:
        raise ValueError(f"t-SNE input must have at least 15 samples and 15 features. Got {X_dense.shape}.")

    plot_tsne_on_features(
        X_dense,
        labels=labels,
        title=f"{title_postfix}",
        outpath=os.path.join(outdir, "tsne_on_dense_features.pdf"),
        perplexity=dense_tsne_perplexity,
        random_state=42,
        max_iter=1000,
        metric="cosine",
    )
