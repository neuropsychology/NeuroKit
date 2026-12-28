import io

from ._warnings import _optional_import


def fig2img(fig):
    """Matplotlib Figure to PIL Image

    Convert a Matplotlib figure to a PIL Image

    Parameters
    ----------
    fig : plt.figure
        Matplotlib figure.

    Returns
    ----------
    list
        The rescaled values.


    Examples
    ----------
    .. ipython:: python

      import neurokit2 as nk
      import matplotlib.pyplot as plt

      plt.plot([1, 2, 3, 4, 5])  # Make plot
      fig = plt.gcf()  # Get current figure
      nk.fig2img(fig)  # Convert to PIL Image
      plt.close(fig)  # Close figure

    """

    with _optional_import():
        import PIL.Image

    buffer = io.BytesIO()
    fig.savefig(buffer)
    buffer.seek(0)
    img = PIL.Image.open(buffer)
    return img
