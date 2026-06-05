import typer
import sys
from loguru import logger

from .config import settings
from .data import load_data
from .model import DimReduction
from .visualizer import DRVisualizer

app = typer.Typer(help="Dimensionality Reduction CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def reduce(dataset: str = typer.Option("wine", help="Dataset: iris, wine, breast_cancer")):
    logger.info(f"Reducing {dataset} with PCA...")
    X, y, fn = load_data(dataset)
    dr = DimReduction(n_components=2)
    X_2d = dr.fit_transform(X)
    ev = dr.get_explained_variance()
    logger.info(f"Explained variance: {[f'{v:.2%}' for v in ev]}, total={sum(ev):.2%}")
    DRVisualizer.plot_2d(X_2d, y, save_path=settings.plots_dir / "pca_2d.png")
    DRVisualizer.plot_variance(ev, save_path=settings.plots_dir / "pca_variance.png")
    logger.success("Done!")


if __name__ == "__main__":
    app()
