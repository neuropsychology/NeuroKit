import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.signal

import neurokit2 as nk


# =============================================================================
# Signal
# =============================================================================


def test_signal_simulate():
    # Warning for nyquist criterion
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"Skipping requested frequency.*cannot be resolved.*"):
        nk.signal_simulate(sampling_rate=100, frequency=11, silent=False)

    # Warning for period duration
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"Skipping requested frequency.*since its period of.*"):
        nk.signal_simulate(duration=1, frequency=0.1, silent=False)


def test_signal_smooth():
    # TODO: test kernels other than "boxcar"
    signal = np.cos(np.linspace(start=0, stop=20, num=1000))
    smooth1 = nk.signal_smooth(signal, kernel="boxcar", size=100)
    smooth2 = nk.signal_smooth(signal, kernel="boxcar", size=500)
    # assert that the signal's amplitude is attenuated more with wider kernels
    assert np.allclose(np.std(smooth1), 0.6044, atol=0.00001)
    assert np.allclose(np.std(smooth2), 0.1771, atol=0.0001)


def test_signal_smooth_boxcar():
    signal = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    np.testing.assert_array_almost_equal(
        nk.signal_smooth(signal, kernel="boxcar", size=3),
        [(1 + 1 + 2) / 3, 2, 3, 4, 5, 6, 7, 8, 9, (9 + 10 + 10) / 3],
    )


@pytest.mark.parametrize("kernel", ["boxcar", "boxzen"])
def test_signal_smooth_integer_signal(kernel):
    # An integer signal must be smoothed like the same values stored as floats
    signal = np.array([1, 2, 4, 4, 5, 9, 7, 8, 12, 10, 3, 1, 6, 8, 2, 5])
    smoothed = nk.signal_smooth(signal, kernel=kernel, size=3)
    expected = nk.signal_smooth(signal.astype(float), kernel=kernel, size=3)
    np.testing.assert_array_almost_equal(smoothed, expected)
    assert not np.allclose(smoothed, np.round(smoothed))  # not truncated to integers


def test_signal_binarize():
    signal = np.cos(np.linspace(start=0, stop=20, num=1000))
    binary = nk.signal_binarize(signal)
    assert len(binary) == 1000

    binary = nk.signal_binarize(list(signal))
    assert len(binary) == 1000


@pytest.mark.parametrize("keep_sd", [None, 0, 0.1, 1])
def test_signal_recompose_keep_sd(keep_sd):
    time = np.arange(1000) / 100
    source = np.sin(2 * np.pi * 0.5 * time)
    noise = 0.01 * np.sin(2 * np.pi * 5 * time)
    components = np.array([source, 0.5 * source, noise])
    original = components.copy()

    # Correlated components must be summed before filtering by their SD.
    expected = np.array([1.5 * source, noise]) if keep_sd in [None, 0] else np.array([1.5 * source])
    recomposed = nk.signal_recompose(components, threshold=0.5, keep_sd=keep_sd)
    # Cluster ordering is arbitrary; compare from largest to smallest SD.
    recomposed = recomposed[np.argsort(np.std(recomposed, axis=1))[::-1]]
    np.testing.assert_allclose(recomposed, expected)
    np.testing.assert_array_equal(components, original)


def test_signal_resample():
    signal = np.cos(np.linspace(start=0, stop=20, num=50))

    downsampled_interpolation = nk.signal_resample(
        signal, method="interpolation", sampling_rate=1000, desired_sampling_rate=500
    )
    downsampled_numpy = nk.signal_resample(signal, method="numpy", sampling_rate=1000, desired_sampling_rate=500)
    downsampled_pandas = nk.signal_resample(signal, method="pandas", sampling_rate=1000, desired_sampling_rate=500)
    downsampled_fft = nk.signal_resample(signal, method="FFT", sampling_rate=1000, desired_sampling_rate=500)
    downsampled_poly = nk.signal_resample(signal, method="poly", sampling_rate=1000, desired_sampling_rate=500)

    # Upsample
    upsampled_interpolation = nk.signal_resample(
        downsampled_interpolation,
        method="interpolation",
        sampling_rate=500,
        desired_sampling_rate=1000,
    )
    upsampled_numpy = nk.signal_resample(downsampled_numpy, method="numpy", sampling_rate=500, desired_sampling_rate=1000)
    upsampled_pandas = nk.signal_resample(downsampled_pandas, method="pandas", sampling_rate=500, desired_sampling_rate=1000)
    upsampled_fft = nk.signal_resample(downsampled_fft, method="FFT", sampling_rate=500, desired_sampling_rate=1000)
    upsampled_poly = nk.signal_resample(downsampled_poly, method="poly", sampling_rate=500, desired_sampling_rate=1000)

    # Check
    rez = pd.DataFrame(
        {
            "Interpolation": upsampled_interpolation - signal,
            "Numpy": upsampled_numpy - signal,
            "Pandas": upsampled_pandas - signal,
            "FFT": upsampled_fft - signal,
            "Poly": upsampled_poly - signal,
        }
    )
    assert np.allclose(np.mean(rez.mean()), 0.0001, atol=0.0001)


def test_signal_resample_interpolation_last_sample():
    # Rounding can put the last position just past the end of the signal, which must not give 0
    resampled = nk.signal_resample(np.ones(512), desired_length=51200, method="interpolation")
    assert np.allclose(resampled, 1)


def test_signal_detrend():
    signal = np.cos(np.linspace(start=0, stop=10, num=1000))  # Low freq
    signal += np.cos(np.linspace(start=0, stop=100, num=1000))  # High freq
    signal += 3  # Add baseline

    rez_nk = nk.signal_detrend(signal, order=1)
    rez_scipy = scipy.signal.detrend(signal, type="linear")
    assert np.allclose(np.mean(rez_nk - rez_scipy), 0, atol=0.000001)

    rez_nk = nk.signal_detrend(signal, order=0)
    rez_scipy = scipy.signal.detrend(signal, type="constant")
    assert np.allclose(np.mean(rez_nk - rez_scipy), 0, atol=0.000001)

    # Tarvainen
    rez_nk = nk.signal_detrend(signal, method="tarvainen2002", regularization=500)
    assert np.allclose(np.mean(rez_nk - signal), -2.941610000384851, atol=0.000001)


def test_signal_filter():
    signal = np.cos(np.linspace(start=0, stop=10, num=1000))  # Low freq
    signal += np.cos(np.linspace(start=0, stop=100, num=1000))  # High freq
    filtered = nk.signal_filter(signal, highcut=10)
    assert np.std(signal) > np.std(filtered)

    with pytest.warns(nk.misc.NeuroKitWarning, match=r"The sampling rate is too low.*"):
        with pytest.raises(ValueError):
            nk.signal_filter(signal, method="bessel", sampling_rate=100, highcut=50)
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"higher than 120 Hz"):
        with pytest.raises(ValueError):
            nk.signal_filter(signal, sampling_rate=100, lowcut=60)
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"higher than 120 Hz"):
        with pytest.raises(ValueError):
            nk.signal_filter(signal, sampling_rate=100, lowcut=60, highcut=10)

    # Generate 10 seconds of signal with 2 Hz oscillation and added 50Hz powerline-noise.
    sampling_rate = 250
    samples = np.arange(10 * sampling_rate)

    signal = np.sin(2 * np.pi * 2 * (samples / sampling_rate))
    powerline = np.sin(2 * np.pi * 50 * (samples / sampling_rate))

    signal_corrupted = signal + powerline
    signal_clean = nk.signal_filter(signal_corrupted, sampling_rate=sampling_rate, method="powerline")

    # import matplotlib.pyplot as plt
    # figure, (ax0, ax1, ax2) = plt.subplots(nrows=3, ncols=1, sharex=True)
    # ax0.plot(signal_corrupted)
    # ax1.plot(signal)
    # ax2.plot(signal_clean * 100)
    # plt.suptitle("Powerline")
    # plt.show()

    assert np.allclose(sum(signal_clean - signal), -2, atol=0.2)

    lowcut = 60
    highcut = 40
    order = 2

    signal_bandstop = nk.signal_filter(
        signal_corrupted, sampling_rate=sampling_rate, lowcut=lowcut, highcut=highcut, method="butterworth", order=order
    )

    freqs = [highcut, lowcut]
    filter_type = "bandstop"
    sos = scipy.signal.butter(order, freqs, btype=filter_type, output="sos", fs=sampling_rate)
    signal_bandstop_scipy = scipy.signal.sosfiltfilt(sos, signal_corrupted)

    # figure, (ax0, ax1, ax2, ax3) = plt.subplots(nrows=4, ncols=1, sharex=True)
    # ax0.plot(signal_corrupted)
    # ax1.plot(signal)
    # ax2.plot(signal_bandstop * 100)
    # ax3.plot(signal_bandstop_scipy * 100)
    # plt.suptitle("Bandstop")
    # plt.show()

    assert np.allclose(signal_bandstop, signal_bandstop_scipy, atol=0.2)


def test_signal_filter_with_missing():
    sampling_rate = 100
    duration_not_missing = 10
    frequency = 2
    signal = np.concatenate(
        [
            nk.signal_simulate(
                duration=duration_not_missing, sampling_rate=sampling_rate, frequency=frequency, random_state=42
            ),
            [np.nan] * 1000,
            nk.signal_simulate(
                duration=duration_not_missing, sampling_rate=sampling_rate, frequency=frequency, random_state=43
            ),
        ]
    )
    samples = np.arange(len(signal))
    powerline = np.sin(2 * np.pi * 50 * (samples / sampling_rate))
    signal_corrupted = signal + powerline
    signal_clean = nk.signal_filter(signal_corrupted, sampling_rate=sampling_rate, method="powerline")
    assert signal_clean.size == signal.size
    assert np.allclose(signal_clean, signal, atol=0.2, equal_nan=True)


def test_signal_interpolate():
    # Test with arrays
    x_axis = np.linspace(start=10, stop=30, num=10)
    signal = np.cos(x_axis)
    x_new = np.arange(1000)

    interpolated = nk.signal_interpolate(x_axis, signal, x_new)
    assert len(interpolated) == 1000
    assert interpolated[0] == signal[0]
    assert interpolated[-1] == signal[-1]

    # Test with Series
    x_axis = pd.Series(x_axis)
    signal = pd.Series(signal)
    x_new = pd.Series(x_new)

    interpolated = nk.signal_interpolate(x_axis, signal, x_new)
    assert len(interpolated) == 1000
    assert interpolated[0] == signal.iloc[0]
    assert interpolated[-1] == signal.iloc[-1]


@pytest.mark.parametrize("x_new", [[-0.1, 0.2, 0.8, 1.1], [2.0, 0.8, -1.0, 0.2]])
@pytest.mark.parametrize(
    "fill_value, left, right",
    [(None, 0.0, 1.0), (-1.0, -1.0, -1.0), ((-1.0, 2.0), -1.0, 2.0), ("extrapolate", None, None)],
)
def test_signal_interpolate_monotone_cubic_bounds(x_new, fill_value, left, right):
    x_new = np.asarray(x_new)
    expected = x_new.copy()
    if fill_value != "extrapolate":
        expected[x_new < 0] = left
        expected[x_new > 1] = right
    actual = nk.signal_interpolate(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        x_new=x_new,
        method="monotone_cubic",
        fill_value=fill_value,
    )
    np.testing.assert_allclose(actual, expected)


def test_signal_findpeaks():
    signal1 = np.cos(np.linspace(start=0, stop=30, num=1000))
    info1 = nk.signal_findpeaks(signal1)

    signal2 = np.concatenate([np.arange(0, 20, 0.1), np.arange(17, 30, 0.1), np.arange(30, 10, -0.1)])
    info2 = nk.signal_findpeaks(signal2)
    assert len(info1["Peaks"]) > len(info2["Peaks"])


def test_signal_zerocrossings_unsigned_direction():
    signal = np.array([5, 0, 0, 7], dtype=np.uint8)
    np.testing.assert_array_equal(nk.signal_zerocrossings(signal, direction="positive"), [2])
    np.testing.assert_array_equal(nk.signal_zerocrossings(signal, direction="negative"), [0])


def test_signal_merge():
    signal1 = np.cos(np.linspace(start=0, stop=10, num=100))
    signal2 = np.cos(np.linspace(start=0, stop=20, num=100))

    signal = nk.signal_merge(signal1, signal2, time1=[0, 10], time2=[-5, 5])
    assert len(signal) == 150
    assert signal[0] == signal2[0] + signal2[0]


@pytest.mark.parametrize("container", [list, pd.Series])
@pytest.mark.parametrize(
    "time1, time2, expected",
    [
        ([0, 4], [0, 4], [11, 22, 33, 44]),
        ([0, 4], [2, 6], [11, 12, 13, 24, 34, 44]),
        ([2, 6], [0, 4], [11, 21, 31, 42, 43, 44]),
    ],
)
def test_signal_merge_input_types(container, time1, time2, expected):
    merged = nk.signal_merge(container([1, 2, 3, 4]), container([10, 20, 30, 40]), time1, time2)
    assert isinstance(merged, np.ndarray)
    np.testing.assert_array_equal(merged, expected)


def test_signal_merge_series_index():
    signal1 = pd.Series([1, 2, 3, 4], index=[10, 11, 12, 13])
    signal2 = pd.Series([10, 20, 30, 40], index=[20, 21, 22, 23])
    np.testing.assert_array_equal(nk.signal_merge(signal1, signal2, [0, 4], [0, 4]), [11, 22, 33, 44])


@pytest.mark.parametrize("unbiased", [False, True])
@pytest.mark.parametrize("method", ["auto", "correlation", "fft"])
def test_signal_autocor(method, unbiased):
    signal = np.array([-1.01, 3.1, -0.03, -0.79, 2.4])
    x = signal - signal.mean()
    n = len(x)
    acov = np.array([np.dot(x[: n - k], x[k:]) / ((n - k) if unbiased else 1) for k in range(n)])

    r, _ = nk.signal_autocor(signal, method=method, unbiased=unbiased)
    np.testing.assert_allclose(r, acov / acov[0])
    assert nk.signal_autocor(signal, lag=1, method=method, unbiased=unbiased)[0] == pytest.approx(r[1])


@pytest.mark.parametrize("lag", [5, -1, 1.5, np.inf, np.nan])
def test_signal_autocor_invalid_lag(lag):
    with pytest.raises(ValueError, match="whole number of samples"):
        nk.signal_autocor([1, 2, 3, 4, 5], lag=lag)


@pytest.mark.parametrize("signal", [np.zeros((20, 1)), np.zeros((20, 3)), [[1.0], [2.0]]])
def test_signal_autocor_multidimensional(signal):
    with pytest.raises(ValueError, match="Multidimensional"):
        nk.signal_autocor(signal)


@pytest.mark.parametrize("method", ["auto", "correlation", "fft"])
def test_signal_autocor_integer_input(method):
    signal = np.array([100, 120, 90, 130, 110, 140, 95, 125, 105, 135], dtype=np.int16)
    r, _ = nk.signal_autocor(signal, demean=False, method=method)
    expected, _ = nk.signal_autocor(signal.astype(float), demean=False, method=method)
    np.testing.assert_allclose(r, expected)


def test_signal_autocor_plot():
    r, _ = nk.signal_autocor(np.sin(np.arange(20)), show=True)
    x = plt.gca().get_lines()[-1].get_xdata()
    plt.close("all")
    np.testing.assert_array_equal(x, np.arange(len(r)))


@pytest.mark.parametrize("change", ["mean", "var", "meanvar"])
def test_signal_changepoints(change):
    signal = np.concatenate([np.zeros(200), np.full(200, 5.0), np.full(200, 10.0)])
    np.testing.assert_array_equal(nk.signal_changepoints(signal, change=change), [200, 400])
    assert len(nk.signal_changepoints(np.full(200, 7.3), change=change)) == 0


@pytest.mark.parametrize("change", ["mean", "var", "meanvar"])
def test_signal_changepoints_noise(change):
    signal = np.random.default_rng(0).normal(size=500)
    assert len(nk.signal_changepoints(signal, change=change)) == 0


@pytest.mark.parametrize("signal", [[], [1.0, 2.0, 4.0], [3.0, 1.0, 2.0, 0.0, 1.0, 3.0]])
def test_signal_changepoints_no_change(signal):
    assert len(nk.signal_changepoints(signal)) == 0


def test_signal_changepoints_integer_overflow():
    signal = np.concatenate([np.zeros(100), np.full(100, 5e9), np.full(100, 1e10)]).astype(np.int64)
    np.testing.assert_array_equal(nk.signal_changepoints(signal, change="mean"), [100, 200])


@pytest.mark.parametrize(
    "kwargs",
    [{"max_imf": 2}, {"std_thr": 0.01}, {"extrema_detection": "simple"}, {"ensemble": True, "trials": 3, "parallel": False}],
)
def test_signal_decompose_emd_options(kwargs):
    signal = nk.signal_simulate(duration=2, sampling_rate=100, frequency=[1, 5], noise=0.05, random_state=42)
    assert np.ndim(nk.signal_decompose(signal, method="emd", **kwargs)) == 2


@pytest.mark.parametrize("convert", [list, pd.Series, lambda signal: signal.reshape(-1, 1)])
def test_signal_decompose_emd_input_types(convert):
    signal = nk.signal_simulate(duration=2, sampling_rate=100, frequency=[1, 5], noise=0.05, random_state=42)
    np.testing.assert_allclose(nk.signal_decompose(convert(signal)), nk.signal_decompose(signal))


def test_signal_decompose_ssa_components():
    signal = np.random.default_rng(0).normal(size=200)
    components = nk.signal_decompose(signal, method="ssa", n_components=10)
    assert components.shape == (10, 200)
    np.testing.assert_allclose(components.sum(axis=0), signal)

    sines = np.sin(2 * np.pi * np.arange(1000) / 50) + 0.5 * np.sin(2 * np.pi * np.arange(1000) / 20)
    assert nk.signal_decompose(sines, method="ssa", n_components=20).shape == (4, 1000)


@pytest.mark.parametrize("method", ["polynomial", "tarvainen2002", "loess"])
def test_signal_detrend_column_input(method):
    signal = nk.signal_simulate(duration=2, sampling_rate=100, noise=0.05, random_state=42)
    expected = nk.signal_detrend(signal, method=method)
    np.testing.assert_allclose(nk.signal_detrend(signal.reshape(-1, 1), method=method), expected)


def test_signal_cyclesegment_any_signal_name():
    signal = np.sin(np.linspace(0, 40 * np.pi, 2000))
    ax = nk.signal_cyclesegment(signal, [100, 500, 900, 1300, 1700], sampling_rate=250, show="return", signal_name="eeg")
    assert ax.get_ylabel() == "eeg"
    plt.close("all")


@pytest.mark.parametrize(
    "format_peaks", [lambda signals, info: info, lambda signals, info: (signals, info), lambda signals, info: signals]
)
def test_signal_cyclesegment_peak_formats(format_peaks):
    ppg = nk.ppg_clean(nk.ppg_simulate(duration=30, sampling_rate=100, random_state=1), sampling_rate=100)
    signals, info = nk.ppg_peaks(ppg, sampling_rate=100)
    cycles, _ = nk.signal_cyclesegment(ppg, format_peaks(signals, info), sampling_rate=100)
    expected, _ = nk.signal_cyclesegment(ppg, info["PPG_Peaks"], sampling_rate=100)
    assert cycles.keys() == expected.keys()


def test_ecg_segment_peak_dict():
    ecg = nk.ecg_clean(nk.ecg_simulate(duration=15, sampling_rate=500, random_state=1), sampling_rate=500)
    _, info = nk.ecg_peaks(ecg, sampling_rate=500)
    assert len(nk.ecg_segment(ecg, rpeaks=info, sampling_rate=500)) == len(info["ECG_R_Peaks"])


@pytest.mark.parametrize("segment", [nk.signal_cyclesegment, nk.ecg_segment])
@pytest.mark.parametrize("peaks", [[], [100, 200, 300]])
def test_segment_too_few_peaks(segment, peaks):
    with pytest.raises(ValueError, match="Too few"):
        segment(np.sin(np.arange(1000)), np.array(peaks, dtype=int), sampling_rate=100)


def test_signal_rate():  # since singal_rate wraps signal_period, the latter is tested as well
    # Test with array.
    duration = 10
    sampling_rate = 1000
    signal = nk.signal_simulate(duration=duration, sampling_rate=sampling_rate, frequency=1)
    info = nk.signal_findpeaks(signal)
    rate = nk.signal_rate(peaks=info["Peaks"], sampling_rate=1000, desired_length=len(signal))
    assert rate.shape[0] == duration * sampling_rate

    # Test with dictionary.produced from signal_findpeaks.
    assert info[list(info.keys())[0]].shape == (info["Peaks"].shape[0],)

    # Test with DataFrame.
    duration = 120
    sampling_rate = 1000
    rsp = nk.rsp_simulate(
        duration=duration,
        sampling_rate=sampling_rate,
        respiratory_rate=15,
        method="sinuosoidal",
        noise=0,
    )
    rsp_cleaned = nk.rsp_clean(rsp, sampling_rate=sampling_rate)
    signals, info = nk.rsp_peaks(rsp_cleaned)
    rate = nk.signal_rate(signals, sampling_rate=sampling_rate, desired_length=duration * sampling_rate)
    assert rate.shape == (signals.shape[0],)

    # Test with dictionary.produced from rsp_findpeaks.
    rate = nk.signal_rate(info, sampling_rate=sampling_rate, desired_length=duration * sampling_rate)
    assert rate.shape == (duration * sampling_rate,)


def test_signal_rate_show():
    peaks = [100, 200, 300, 400]
    rate = nk.signal_rate(peaks, sampling_rate=100, show=True)
    points = plt.gca().collections[0].get_offsets()
    np.testing.assert_allclose(points, np.column_stack([np.array(peaks) / 100, rate]))
    nk.signal_rate({"Peaks": np.array(peaks)}, sampling_rate=100, desired_length=500, show=True)
    plt.close("all")


def test_signal_period():
    # Test warning path of no peaks
    with pytest.warns(nk.NeuroKitWarning, match=r"Too few peaks detected to compute the rate."):
        nk.signal_period(np.zeros(1))


def test_signal_plot():
    # Test with array
    signal = nk.signal_simulate(duration=10, sampling_rate=1000)
    nk.signal_plot(signal, sampling_rate=1000)
    fig = plt.gcf()
    axs = fig.get_axes()
    assert len(axs) == 1
    ax = axs[0]
    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["Signal"]
    assert len(labels) == len(handles) == len([signal])
    assert ax.get_xlabel() == "Time (seconds)"
    plt.close(fig)

    # Test with dataframe
    data = pd.DataFrame(
        {
            "Signal2": np.cos(np.linspace(start=0, stop=20, num=1000)),
            "Signal3": np.sin(np.linspace(start=0, stop=20, num=1000)),
            "Signal4": nk.signal_binarize(np.cos(np.linspace(start=0, stop=40, num=1000))),
        }
    )
    nk.signal_plot(data, sampling_rate=None)
    fig = plt.gcf()
    for ax in fig.get_axes():
        handles, labels = ax.get_legend_handles_labels()
    assert labels == list(data.columns.values)
    assert len(labels) == len(handles) == len(data.columns)
    assert ax.get_xlabel() == "Samples"
    plt.close(fig)

    # Test with list
    signal = nk.signal_binarize(nk.signal_simulate(duration=10))
    phase = nk.signal_phase(signal, method="percents")
    nk.signal_plot([signal, phase])
    fig = plt.gcf()
    for ax in fig.get_axes():
        handles, labels = ax.get_legend_handles_labels()
    assert labels == ["Signal1", "Signal2"]
    assert len(labels) == len(handles) == len([signal, phase])
    assert ax.get_xlabel() == "Samples"
    plt.close(fig)


def test_signal_power():
    signal1 = nk.signal_simulate(duration=20, frequency=1, sampling_rate=500)
    pwr1 = nk.signal_power(signal1, [[0.9, 1.6], [1.4, 2.0]], sampling_rate=500, show=True)

    signal2 = nk.signal_simulate(duration=20, frequency=1, sampling_rate=100)
    pwr2 = nk.signal_power(signal2, [[0.9, 1.6], [1.4, 2.0]], sampling_rate=100)

    assert np.allclose(np.mean(pwr1.iloc[0] - pwr2.iloc[0]), 0, atol=0.01)

    # Test show=True
    fig = plt.gcf()
    try:
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert ax.get_title() == "Power Spectral Density (PSD) for Frequency Domains"
        assert ax.get_xlabel() == "Frequency (Hz)"
        assert len(ax.collections) > 0
    finally:
        plt.close(fig)

    # Single float-tuple band with show=True and continuous=True DataFrame shape/columns
    pwr_single = nk.signal_power(signal2, (0.9, 1.6), sampling_rate=100, show=True)
    plt.close("all")
    assert pwr_single.shape == (1, 1)

    pwr_cont = nk.signal_power(signal2, [(0.9, 1.6), (1.4, 2.0)], sampling_rate=100, continuous=True)
    assert pwr_cont.shape == (len(signal2), 2)
    assert list(pwr_cont.columns) == ["0.90-1.60Hz", "1.40-2.00Hz"]


def test_signal_timefrequency():
    signal = nk.signal_simulate(duration=50, frequency=5) + 2 * nk.signal_simulate(duration=50, frequency=20)

    # short-time fourier transform
    frequency, time, stft = nk.signal_timefrequency(signal, method="stft", min_frequency=1, max_frequency=50, show=False)

    assert len(frequency) == stft.shape[0]
    assert len(time) == stft.shape[1]
    indices_freq5 = np.logical_and(frequency > 3, frequency < 7)
    indices_freq20 = np.logical_and(frequency > 18, frequency < 22)
    assert np.sum(stft[indices_freq5]) < np.sum(stft[indices_freq20])

    # wavelet transform
    frequency, time, cwtm = nk.signal_timefrequency(signal, method="cwt", max_frequency=50, show=False)

    assert len(frequency) == cwtm.shape[0]
    assert len(time) == cwtm.shape[1]
    indices_freq5 = np.logical_and(frequency > 3, frequency < 7)
    indices_freq20 = np.logical_and(frequency > 18, frequency < 22)
    assert np.sum(cwtm[indices_freq5]) < np.sum(cwtm[indices_freq20])

    # Test the wavelet alternative wavelet pick a random wavelet
    frequency, time, cwtm = nk.signal_timefrequency(signal, method="cwt_cgau1", max_frequency=50, show=False)

    assert len(frequency) == cwtm.shape[0]
    assert len(time) == cwtm.shape[1]

    # wvd
    frequency, time, wvd = nk.signal_timefrequency(signal, method="wvd", max_frequency=50, show=False)
    assert len(frequency) == wvd.shape[0]
    assert len(time) == wvd.shape[1]
    indices_freq5 = np.logical_and(frequency > 3, frequency < 7)
    indices_freq20 = np.logical_and(frequency > 18, frequency < 22)
    assert np.sum(wvd[indices_freq5]) < np.sum(wvd[indices_freq20])

    # pwvd
    frequency, time, pwvd = nk.signal_timefrequency(signal, method="pwvd", max_frequency=50, show=False)
    assert len(frequency) == pwvd.shape[0]
    assert len(time) == pwvd.shape[1]
    indices_freq5 = np.logical_and(frequency > 3, frequency < 7)
    indices_freq20 = np.logical_and(frequency > 18, frequency < 22)
    assert np.sum(pwvd[indices_freq5]) < np.sum(pwvd[indices_freq20])


def test_signal_psd(recwarn):
    from neurokit2.signal.signal_psd import _signal_psd_burg, _signal_psd_from_arma

    warnings.simplefilter("always")

    data = nk.data("bio_eventrelated_100hz")
    out = nk.signal_psd(data["ECG"], sampling_rate=100)

    assert list(out.columns) == ["Frequency", "Power"]

    # Parseval check: unnormalized one-sided Burg PSD must integrate to signal variance (not 2x variance)
    rng = np.random.default_rng(42)
    white = rng.standard_normal(4000) * 2.0
    psd_burg = nk.signal_psd(white, sampling_rate=100, method="burg", normalize=False, min_frequency=0)
    psd_welch = nk.signal_psd(white, sampling_rate=100, method="welch", normalize=False, min_frequency=0)
    assert np.isclose(np.trapezoid(psd_burg["Power"], psd_burg["Frequency"]), np.var(white), rtol=0.05)
    assert np.isclose(
        np.trapezoid(psd_burg["Power"], psd_burg["Frequency"]),
        np.trapezoid(psd_welch["Power"], psd_welch["Frequency"]),
        rtol=0.1,
    )

    # Order criteria variants, short-signal DoF guard (N=18, order=16), and constant-signal zero guard
    for crit in ["AIC", "KIC", "FPE", "MDL", None]:
        psd_c = nk.signal_psd(white[:200].tolist(), sampling_rate=100, method="burg", order=6, order_criteria=crit)
        assert len(psd_c) > 0
    for crit in ["AIC", "KIC", "FPE"]:
        psd_short = nk.signal_psd(white[:3], sampling_rate=100, method="burg", order=2, order_criteria=crit, min_frequency=1)
        assert np.all(np.isfinite(psd_short["Power"]))
    with pytest.raises(ValueError, match="unknown criteria"):
        nk.signal_psd(white[:50], sampling_rate=100, method="burg", order=4, order_criteria="UNKNOWN")
    with pytest.raises(ValueError, match="unknown 'side'"):
        _signal_psd_burg(white[:50], sampling_rate=100, order=4, side="invalid")
    psd_zero = nk.signal_psd(np.zeros(200), sampling_rate=100, method="burg", normalize=True, min_frequency=1)
    assert np.all(psd_zero["Power"] == 0.0)

    # Direct ARMA/Burg helper coverage (two-sided, centerdc, odd nfft, MA model)
    f_two, p_two = _signal_psd_burg(white[:200], sampling_rate=100, order=4, side="two-sided")
    f_cdc, p_cdc = _signal_psd_burg(white[:200], sampling_rate=100, order=4, side="centerdc")
    assert len(f_two) == len(p_two) and len(f_cdc) == len(p_cdc)
    p_odd = _signal_psd_from_arma(
        ar=np.array([-0.5]), ma=np.array([0.2]), rho=1.0, sampling_rate=100, nfft=101, side="one-sided"
    )
    assert len(p_odd) == 51

    # Odd-length FFT must place frequency bins at exact rfftfreq positions
    t_odd = np.arange(201) / 201.0
    sig_odd = np.cos(2 * np.pi * 10.0 * t_odd)
    psd_fft = nk.signal_psd(sig_odd, sampling_rate=201, method="fft", min_frequency=0)
    assert np.isclose(psd_fft.loc[psd_fft["Power"].idxmax(), "Frequency"], 10.0)

    # Lomb-Scargle with sampling_rate=None uses 1 / median(diff(t)) for default min_frequency (and hrv_frequency plot)
    t_irreg = np.arange(200, dtype=float) * 0.01
    psd_lomb_none = nk.signal_psd(np.sin(2 * np.pi * 5 * t_irreg), sampling_rate=None, t=t_irreg, method="lomb")
    assert np.isclose(psd_lomb_none["Frequency"].min(), (2 / 0.01) / 100, atol=0.1)

    ecg = nk.ecg_simulate(duration=60, sampling_rate=500, heart_rate=70, random_state=42)
    _, peaks = nk.ecg_peaks(ecg, sampling_rate=500)
    hrv_lomb = nk.hrv_frequency(peaks, sampling_rate=500, interpolation_rate=None, psd_method="lomb", show=True)
    plt.close("all")
    assert np.isfinite(hrv_lomb["HRV_HF"].iloc[0])

    with pytest.raises(ValueError, match="not recognized"):
        nk.signal_psd(white[:100], sampling_rate=100, method="invalid_method")
    with pytest.raises(ValueError, match="'t' must be provided"):
        nk.signal_psd(white[:100], sampling_rate=None, method="lomb")


@pytest.mark.parametrize("method", ["burg", "fft", "lomb"])
@pytest.mark.parametrize("sampling_rate", [50, 100])
def test_signal_psd_density(method, sampling_rate):
    # A power density integrates to the variance of the signal, whatever the method and sampling rate
    pytest.importorskip("astropy")
    signal = np.random.default_rng(0).standard_normal(2000)
    psd = nk.signal_psd(signal, sampling_rate=sampling_rate, method=method, normalize=False)
    assert np.trapezoid(psd["Power"], psd["Frequency"]) == pytest.approx(np.var(signal), rel=0.05)


def test_signal_psd_lomb_density_uneven():
    # With uneven sampling, the density is scaled by the mean sampling interval
    pytest.importorskip("astropy")
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.5, 1.5, 2000))
    signal = rng.standard_normal(2000)
    psd = nk.signal_psd(signal, sampling_rate=None, method="lomb", normalize=False, t=t, max_frequency=0.5)
    assert np.trapezoid(psd["Power"], psd["Frequency"]) == pytest.approx(np.var(signal), rel=0.05)


def test_signal_psd_min_frequency_timestamps():
    # Timestamps and sampling rate should give the same default min_frequency
    pytest.importorskip("astropy")
    signal = nk.signal_simulate(duration=100, sampling_rate=4, frequency=0.2, random_state=42)
    psd = nk.signal_psd(signal, sampling_rate=4, method="lomb")
    psd_t = nk.signal_psd(signal, sampling_rate=None, method="lomb", t=np.arange(len(signal)) / 4)
    assert psd_t["Frequency"].min() == pytest.approx(psd["Frequency"].min())


@pytest.mark.parametrize("method", ["burg", "fft", "welch"])
def test_signal_psd_min_frequency_rounding(method):
    # The default min_frequency is a frequency of the spectrum and should always be included
    for n in range(400, 600, 10):
        signal = np.random.default_rng(0).standard_normal(n)
        psd = nk.signal_psd(signal, sampling_rate=100, method=method)
        assert psd["Frequency"].min() == pytest.approx(4 * 100 / n)


def test_signal_distort():
    signal = nk.signal_simulate(duration=10, frequency=0.5, sampling_rate=10)

    # Warning for nyquist criterion
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"Skipping requested noise frequency.*cannot be resolved.*"):
        nk.signal_distort(signal, sampling_rate=10, noise_amplitude=1, silent=False)

    # Warning for period duration
    with pytest.warns(nk.misc.NeuroKitWarning, match=r"Skipping requested noise frequency.*since its period of.*"):
        signal = nk.signal_simulate(duration=1, frequency=1, sampling_rate=10)
        nk.signal_distort(signal, noise_amplitude=1, noise_frequency=0.1, silent=False)


def test_signal_surrogate():
    # Logistic map
    r = 3.95
    x = np.empty(450)
    x[0] = 0.5
    for i in range(1, len(x)):
        x[i] = r * x[i - 1] * (1 - x[i - 1])
    x = x[50:]
    # Create surrogate
    surrogate = nk.signal_surrogate(x, method="IAAFT", random_state=127)
    # Check mean and variance
    assert np.allclose(np.mean(x), np.mean(surrogate))
    assert np.allclose(np.var(x), np.var(surrogate))
    # Check distribution
    assert np.allclose(np.histogram(x, 10, (0, 1))[0], np.histogram(surrogate, 10, (0, 1))[0], atol=1)
    # Check spectrum
    assert np.mean(np.abs(np.abs(np.fft.rfft(surrogate - np.mean(surrogate))) - np.abs(np.fft.rfft(x - np.mean(x))))) < 0.1


def test_signal_quality():
    # smoke test for each signal type
    duration = 30
    sampling_rate = 100
    random_state = 42
    freq = 1

    for signal_type in ["ppg", "ecg", "rsp"]:
        # setup for this signal
        if signal_type == "ppg":
            signal = nk.ppg_simulate(
                duration=duration,
                ibi_randomness=0,
                frequency_modulation=0,
                powerline_amplitude=0,
                motion_amplitude=0,
                random_state=random_state,
                sampling_rate=sampling_rate,
            )
            _, peaks = nk.ppg_peaks(signal, sampling_rate=sampling_rate)
            cycle_inds = peaks["PPG_Peaks"]
        elif signal_type == "ecg":
            signal = nk.ecg_simulate(duration=duration, noise=0, random_state=random_state, sampling_rate=sampling_rate)
            _, rpeaks = nk.ecg_peaks(signal, sampling_rate=sampling_rate)
            cycle_inds = rpeaks["ECG_R_Peaks"]
        elif signal_type == "rsp":
            signal = nk.rsp_simulate(duration=duration, noise=0, random_state=random_state, sampling_rate=sampling_rate)
            signal = -1 * scipy.signal.detrend(signal)
            _, peaks = nk.rsp_peaks(signal, sampling_rate=sampling_rate, method="bettermann1996")
            cycle_inds = peaks["RSP_Peaks"]

        # assess quality for this signal using each method
        for method in ["templatematch", "dissimilarity", "ici"]:
            if method == "ici" and signal_type == "rsp":
                # ASSERTION: Check that the specific ValueError is raised
                with pytest.raises(ValueError, match=r"`method` 'ici' is only supported for 'ppg' and 'ecg' signal types."):
                    # Call the function with the problematic inputs
                    quality = nk.signal_quality(
                        signal, sampling_rate=sampling_rate, cycle_inds=cycle_inds, signal_type=signal_type, method=method
                    )
                continue  # skip for ICI and RSP (as these aren't compatible)
            quality = nk.signal_quality(
                signal, sampling_rate=sampling_rate, cycle_inds=cycle_inds, signal_type=signal_type, method=method
            )
            # check output is of expected length (same length as input signal)
            assert len(quality) == duration * sampling_rate

            # Check regressions in outputs
            if signal_type == "ppg":
                if method == "templatematch":
                    assert np.isclose(np.mean(quality), 1, atol=1e-2)
                elif method == "dissimilarity":
                    assert np.isclose(np.mean(quality), 0, atol=1e-3)
                elif method == "ici":
                    assert np.isclose(np.mean(quality), 1, atol=1e-3)
            elif signal_type == "ecg":
                if method == "templatematch":
                    assert np.isclose(np.mean(quality), 1, atol=1e-1)
                elif method == "dissimilarity":
                    assert np.isclose(np.mean(quality), 0, atol=1e-3)
                elif method == "ici":
                    assert np.isclose(np.mean(quality), 1, atol=1e-1)
            elif signal_type == "rsp":
                if method == "templatematch":
                    assert np.isclose(np.mean(quality), 1, atol=1e-2)
                elif method == "dissimilarity":
                    assert np.isclose(np.mean(quality), 0, atol=1e-3)

    # Test on zero signals
    signal_zeros = np.zeros(sampling_rate * duration)
    peaks = np.array([])

    # Test unknown method name
    with pytest.raises(ValueError, match="method does not exist in signal_quality"):
        _ = nk.signal_quality(signal_zeros, cycle_inds=[1], signal_type="ecg", method="unknown", sampling_rate=sampling_rate)

    with pytest.raises(ValueError, match="require at least one detected peak."):
        _ = nk.signal_quality(
            signal_zeros, cycle_inds=peaks, signal_type="ecg", method="templatematch", sampling_rate=sampling_rate
        )

    with pytest.raises(ValueError, match="require at least one detected peak."):
        _ = nk.signal_quality(
            signal_zeros, cycle_inds=peaks, signal_type="ecg", method="dissimilarity", sampling_rate=sampling_rate
        )

    quality = nk.signal_quality(signal_zeros, cycle_inds=peaks, signal_type="ecg", method="ici", sampling_rate=sampling_rate)

    assert np.allclose(quality, np.zeros_like(quality))

    # Test on sine waves (quality should be perfect)
    # Generate initial signal
    signal = nk.signal_simulate(duration=duration, frequency=freq, sampling_rate=sampling_rate)
    peaks = nk.signal_findpeaks(signal)["Peaks"]

    # Add phase such that the signal starts with a peak
    first_peak = peaks[0]
    signal = signal[first_peak:]
    peaks = peaks[1:] - first_peak

    quality = nk.signal_quality(
        signal, cycle_inds=peaks, signal_type="ecg", method="templatematch", sampling_rate=sampling_rate
    )
    assert np.allclose(quality, np.ones_like(quality))

    quality = nk.signal_quality(
        signal, cycle_inds=peaks, signal_type="ecg", method="dissimilarity", sampling_rate=sampling_rate
    )
    assert np.allclose(quality, np.zeros_like(quality))

    # Test on signals that cancel each other out
    signal = nk.signal_simulate(duration=duration, frequency=freq, sampling_rate=sampling_rate)
    peaks = nk.signal_findpeaks(signal)["Peaks"]

    first_peak = peaks[0] + 25
    last_peak = peaks[-1] + 25
    mid_peak = peaks[15] - 75
    signal = signal[first_peak:]
    peaks = peaks[1:-1] - first_peak
    signal[mid_peak:] = -signal[mid_peak:]
    peaks = [peak if peak < len(signal) // 2 else peak + 100 for peak in peaks]

    signal = signal[:last_peak]
    peaks_s = np.zeros_like(signal)
    peaks_s[peaks] = 1

    quality = nk.signal_quality(
        signal, cycle_inds=peaks, signal_type="ecg", method="templatematch", sampling_rate=sampling_rate
    )
    assert np.isclose(np.mean(quality), 0, atol=1e-3)

    quality = nk.signal_quality(
        signal, cycle_inds=peaks, signal_type="ecg", method="dissimilarity", sampling_rate=sampling_rate
    )
    assert np.isclose(np.mean(quality), 0, atol=1e-1)

    # Test signals without peaks
    signal_zeros = np.zeros(sampling_rate * duration)
    peaks = np.array([])

    with pytest.raises(ValueError, match="`templatematch` and `dissimilarity` require at least one detected peak."):
        _ = nk.signal_quality(
            signal_zeros, cycle_inds=peaks, signal_type="ecg", method="templatematch", sampling_rate=sampling_rate
        )

    with pytest.raises(ValueError, match="`templatematch` and `dissimilarity` require at least one detected peak."):
        _ = nk.signal_quality(
            signal_zeros, cycle_inds=peaks, signal_type="ecg", method="dissimilarity", sampling_rate=sampling_rate
        )

    quality = nk.signal_quality(signal_zeros, cycle_inds=peaks, signal_type="ecg", method="ici", sampling_rate=sampling_rate)

    assert np.allclose(quality, np.zeros_like(quality))


def test_signal_formatpeaks_drops_every_nan_index():
    # Each nan index must be dropped with its own value, not only the first one
    info = {
        "SCR_Peaks": np.array([10, 20, 30, 40]),
        "SCR_Recovery": np.array([np.nan, 25.0, np.nan, 45.0]),
        "SCR_RecoveryTime": np.array([np.nan, 0.5, np.nan, 0.7]),
    }
    signals = nk.signal_formatpeaks(
        info, desired_length=50, peak_indices=info["SCR_Peaks"], other_indices=info["SCR_Recovery"]
    )

    recovery_time = signals["SCR_RecoveryTime"]
    assert recovery_time[25] == 0.5
    assert recovery_time[45] == 0.7
    assert np.count_nonzero(recovery_time) == 2
    assert np.all(np.where(signals["SCR_Recovery"] != 0)[0] == [25, 45])


def test_signal_flatline_constant_signal():
    # A constant signal is entirely flat; its largest change is 0, which used
    # to make the threshold 0 so that no sample was counted as flat.
    assert nk.signal_flatline(np.ones(100)) == 1.0
    signal = np.concatenate([np.zeros(50), np.sin(np.linspace(0, 10, 50))])
    assert 0 < nk.signal_flatline(signal) < 1
