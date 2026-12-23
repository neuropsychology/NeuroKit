import os
import sys

import numpy as np
import pytest

import neurokit2 as nk


path_data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# =============================================================================
# Data
# =============================================================================


def test_read_acqknowledge():
    df, sampling_rate = nk.read_acqknowledge(os.path.join(path_data, "acqnowledge.acq"), sampling_rate=2000)
    assert sampling_rate == 2000
    assert isinstance(sampling_rate, int)

    df, sampling_rate = nk.read_acqknowledge(os.path.join(path_data, "acqnowledge.acq"), sampling_rate="max")
    assert sampling_rate == 4000
    assert isinstance(sampling_rate, int)


def test_data():
    dataset = "bio_eventrelated_100hz"

    data = nk.data(dataset)
    assert len(data.columns) == 4
    assert data.size == 15000 * 4
    assert all(elem in ["ECG", "EDA", "Photosensor", "RSP"] for elem in np.array(data.columns.values, dtype=str))

    dataset2 = "bio_eventrelated_100hz.csv"

    data2 = nk.data(dataset2)
    assert len(data.columns) == len(data2.columns)
    assert data2.size == data.size
    assert all(elem in np.array(data.columns.values, dtype=str) for elem in np.array(data2.columns.values, dtype=str))


@pytest.mark.parametrize(
    "module, package, function, args",
    [
        ("bioread", "bioread", nk.read_acqknowledge, ["file.acq"]),
        # Install name differs from the import name
        ("cv2", "opencv-python", nk.read_video, ["video.mp4"]),
        # Submodule
        ("astropy.timeseries", "astropy", nk.signal_psd, [np.arange(100), 100, "lomb"]),
    ],
)
def test_missing_optional_package(monkeypatch, module, package, function, args):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=rf"^NeuroKit error: {function.__name__}\(\).*`pip install {package}`"):
        function(*args)
