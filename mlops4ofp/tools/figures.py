from pathlib import Path
import matplotlib.pyplot as plt

def save_figure(fig_path: Path, plot_fn, figsize=(10, 4)):
    """
    Run a plotting function and save the figure.
    plot_fn must contain ONLY drawing code (no savefig).
    """
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=figsize)
    plot_fn()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
 