import numpy as np
import pandas as pd
import pytest

import neurokit2 as nk
from neurokit2 import misc
from neurokit2.hrv.hrv_nonlinear import _hrv_symbolic_classify


def test_hrv_time():
    ecg_slow = nk.ecg_simulate(duration=60, sampling_rate=1000, heart_rate=60, random_state=42)
    ecg_fast = nk.ecg_simulate(duration=60, sampling_rate=1000, heart_rate=150, random_state=42)

    _, peaks_slow = nk.ecg_process(ecg_slow, sampling_rate=1000)
    _, peaks_fast = nk.ecg_process(ecg_fast, sampling_rate=1000)

    hrv_slow = nk.hrv_time(peaks_slow, sampling_rate=1000)
    hrv_fast = nk.hrv_time(peaks_fast, sampling_rate=1000)

    assert np.all(hrv_fast["HRV_RMSSD"] < hrv_slow["HRV_RMSSD"])
    assert np.all(hrv_fast["HRV_MeanNN"] < hrv_slow["HRV_MeanNN"])
    assert np.all(hrv_fast["HRV_SDNN"] < hrv_slow["HRV_SDNN"])
    assert np.all(hrv_fast["HRV_CVNN"] < hrv_slow["HRV_CVNN"])
    assert np.all(hrv_fast["HRV_CVSD"] < hrv_slow["HRV_CVSD"])
    assert np.all(hrv_fast["HRV_MedianNN"] < hrv_slow["HRV_MedianNN"])
    assert np.all(hrv_fast["HRV_MadNN"] < hrv_slow["HRV_MadNN"])
    assert np.all(hrv_fast["HRV_MCVNN"] < hrv_slow["HRV_MCVNN"])
    assert np.all(hrv_fast["HRV_pNN50"] == hrv_slow["HRV_pNN50"])
    assert np.all(hrv_fast["HRV_pNN20"] < hrv_slow["HRV_pNN20"])
    assert np.all(hrv_fast["HRV_TINN"] < hrv_slow["HRV_TINN"])
    assert np.all(hrv_fast["HRV_HTI"] != hrv_slow["HRV_HTI"])


def test_sdann_keeps_the_last_interval_in_the_window():
    # 180 one-second intervals, except the one that ends at 59.5 s.
    rri = [1000] * 180
    rri[58] = 1500
    out = nk.hrv_time({"RRI": rri})
    first = np.array([1000] * 58 + [1500], dtype=float)
    assert out["HRV_SDANN1"].iloc[0] == pytest.approx(np.std([first.mean(), 1000.0, 1000.0], ddof=1))
    assert out["HRV_SDNNI1"].iloc[0] == pytest.approx(np.mean([first.std(ddof=1), 0.0, 0.0]))


def test_hrv_time_preserves_timestamps_in_window_metrics():
    rri = np.repeat([750.0, 1000.0, 1250.0], 120)
    rri_time = np.cumsum(rri / 1000)
    rri_time[120:] += 91
    rri_time[240:] += 121

    result = nk.hrv_time({"RRI": rri, "RRI_Time": rri_time})

    assert result["HRV_SDANN1"].iloc[0] == pytest.approx(208.63074009907007)
    assert result["HRV_SDANN2"].iloc[0] == pytest.approx(209.16500663351889)
    assert result["HRV_SDNNI1"].iloc[0] == pytest.approx(0.0)
    assert result["HRV_SDNNI2"].iloc[0] == pytest.approx(0.0)

    rri = np.tile([750.0, 850.0], 75)
    rri_time = np.cumsum(rri / 1000)
    rri_time[70:] += 70

    result = nk.hrv_time({"RRI": rri, "RRI_Time": rri_time})

    assert np.isnan(result["HRV_SDANN1"].iloc[0])
    assert np.isnan(result["HRV_SDNNI1"].iloc[0])


def test_hrv_time_contiguous_timestamps_preserve_window_metrics():
    rri = np.repeat([750.0, 1000.0, 1250.0], 120)
    implicit = nk.hrv_time({"RRI": rri})
    explicit = nk.hrv_time({"RRI": rri, "RRI_Time": np.cumsum(rri / 1000)})
    columns = [name for name in implicit.columns if "SDANN" in name or "SDNNI" in name]

    np.testing.assert_allclose(implicit[columns], explicit[columns], equal_nan=True)


def test_hrv_time_tinn_preserves_repeated_distribution():
    rri = np.repeat(np.arange(600.0, 850.0, 25.0), [1, 2, 8, 20, 35, 50, 30, 15, 5, 1])
    original = nk.hrv_time({"RRI": rri}, binsize=25)["HRV_TINN"].iloc[0]
    repeated = nk.hrv_time({"RRI": np.tile(rri, 100)}, binsize=25)["HRV_TINN"].iloc[0]

    assert original == pytest.approx(175.0)
    assert repeated == pytest.approx(original)


def test_hrv_time_tinn_fits_triangle_with_sparse_tails():
    # The histogram is exactly a triangle with base [600, 850] and peak 725,
    # apart from one isolated interval on either side of the triangle.
    rri = np.concatenate(([505.0], np.repeat(np.arange(625.0, 850.0, 25.0), [2, 4, 6, 8, 10, 8, 6, 4, 2]), [905.0]))
    result = nk.hrv_time({"RRI": rri}, binsize=25)
    assert result["HRV_TINN"].iloc[0] == pytest.approx(250.0)


def test_hrv_time_tinn_is_robust_to_isolated_interval():
    rng = np.random.default_rng(1)
    rri = rng.normal(800, 30, 600)
    tinn = nk.hrv_time({"RRI": rri})["HRV_TINN"].iloc[0]
    tinn_outlier = nk.hrv_time({"RRI": np.append(rri, 500.0)})["HRV_TINN"].iloc[0]
    tinn_wide = nk.hrv_time({"RRI": rng.normal(800, 60, 600)})["HRV_TINN"].iloc[0]

    assert 100 < tinn < 200
    assert 100 < tinn_outlier < 200
    assert tinn_wide > 1.5 * tinn


def test_hrv_frequency():
    # Test frequency domain
    ecg1 = nk.ecg_simulate(duration=60, sampling_rate=2000, heart_rate=70, random_state=42)
    _, peaks1 = nk.ecg_process(ecg1, sampling_rate=2000)
    hrv1 = nk.hrv_frequency(peaks1, sampling_rate=2000)

    ecg2 = nk.signal_resample(ecg1, sampling_rate=2000, desired_sampling_rate=500)
    _, peaks2 = nk.ecg_process(ecg2, sampling_rate=500)
    hrv2 = nk.hrv_frequency(peaks2, sampling_rate=500)

    assert np.allclose(hrv1["HRV_HF"] - hrv2["HRV_HF"], 0, atol=1.5)
    assert np.isnan(hrv1["HRV_ULF"][0])
    assert np.isnan(hrv1["HRV_VLF"][0])
    assert np.isnan(hrv2["HRV_ULF"][0])
    assert np.isnan(hrv2["HRV_VLF"][0])


def test_hrv():
    ecg = nk.ecg_simulate(duration=120, sampling_rate=1000, heart_rate=110, random_state=42)

    _, peaks = nk.ecg_process(ecg, sampling_rate=1000)

    ecg_hrv = nk.hrv(peaks, sampling_rate=1000)

    assert np.isclose(ecg_hrv["HRV_RMSSD"].values[0], 3.526, atol=0.1)


def test_hrv_rqa():
    intervals = np.tile([900, 1000, 1100, 950, 1050], 8)
    peaks = np.r_[0, np.cumsum(intervals)]

    rqa = nk.hrv_rqa(peaks, sampling_rate=1000)

    assert rqa.shape == (1, 15)
    assert set(rqa.columns) == {
        "RecurrenceRate",
        "DiagRec",
        "Determinism",
        "DeteRec",
        "L",
        "Divergence",
        "LEn",
        "Laminarity",
        "LamiDet",
        "TrappingTime",
        "VMax",
        "VEn",
        "W",
        "WMax",
        "WEn",
    }


def test_hrv_rqa_parameters():
    intervals = np.tile([900, 1000, 1100, 950, 1050], 8)
    peaks = np.r_[0, np.cumsum(intervals)]

    rqa_default = nk.hrv_rqa(peaks, sampling_rate=1000)
    rqa_custom = nk.hrv_rqa(peaks, sampling_rate=1000, dimension=3, delay=2, tolerance=10)

    assert not np.isclose(rqa_default["RecurrenceRate"].iloc[0], rqa_custom["RecurrenceRate"].iloc[0])


def test_hrv_rqa_tolerance():
    import scipy.spatial

    from neurokit2.hrv.hrv_utils import _hrv_format_input

    rng = np.random.default_rng(0)
    intervals = 1000 + 50 * np.sin(np.arange(300) / 3) + rng.normal(0, 20, 300)
    peaks = np.r_[0, np.cumsum(intervals)].astype(int)

    # Zimatore et al. (2021): half the mean distance between all pairs of points of the detrended
    # RR intervals, in the embedding space of the recurrence matrix
    rri, _, _ = _hrv_format_input(peaks, sampling_rate=1000)
    rri = nk.signal_detrend(rri, method="polynomial", order=1)
    for dimension, delay in [(7, 1), (3, 2)]:
        embedded = nk.complexity_embedding(rri, dimension=dimension, delay=delay)
        radius = 0.5 * np.mean(scipy.spatial.distance.pdist(embedded))
        rqa = nk.hrv_rqa(peaks, sampling_rate=1000, dimension=dimension, delay=delay)
        pd.testing.assert_frame_equal(
            rqa, nk.hrv_rqa(peaks, sampling_rate=1000, dimension=dimension, delay=delay, tolerance=radius)
        )
    # The radius used to be computed on the RR intervals alone (times sqrt(2)), which left about
    # 0.3% of recurrences at dimension 7
    assert 0.05 < nk.hrv_rqa(peaks, sampling_rate=1000)["RecurrenceRate"][0] < 0.3

    # The radius uses the same distance as the recurrence matrix
    embedded = nk.complexity_embedding(rri, dimension=7, delay=1)
    radius = 0.5 * np.mean(scipy.spatial.distance.pdist(embedded, "chebyshev"))
    pd.testing.assert_frame_equal(
        nk.hrv_rqa(peaks, sampling_rate=1000, distance="chebyshev"),
        nk.hrv_rqa(peaks, sampling_rate=1000, distance="chebyshev", tolerance=radius),
    )


def test_hrv_rqa_short_input():
    with pytest.raises(ValueError, match=r"dimension \* delay"):
        nk.hrv_rqa([0, 1000, 2100], sampling_rate=1000)


def test_hrv_show_ppg_peaks():
    """hrv(show=True) should plot peaks from ppg_peaks(), not only ECG_R_Peaks."""
    import matplotlib.pyplot as plt

    ppg = nk.ppg_simulate(duration=60, sampling_rate=100, heart_rate=70, random_state=42)
    _, info = nk.ppg_peaks(nk.ppg_clean(ppg, sampling_rate=100), sampling_rate=100)

    hrv = nk.hrv(info, sampling_rate=100, show=True)
    plt.close("all")

    assert "PPG_Peaks" in info
    assert hrv["HRV_MeanNN"].iloc[0] > 0


def test_hrv_tuple_input():
    """HRV should accept peaks and sampling rate supplied as a tuple."""
    peaks = [0, 1000, 2100, 3150, 4300, 5300]

    hrv = nk.hrv_time((peaks, 1000))

    assert hrv["HRV_MeanNN"].iloc[0] == 1060


def test_hrv_tuple_metadata_input():
    """HRV should accept the (signals, info) tuples returned by processing functions."""
    peaks = [0, 1000, 2100, 3150, 4300, 5300]
    signals = pd.DataFrame({"ECG_R_Peaks": np.zeros(peaks[-1] + 1)})
    signals.loc[peaks, "ECG_R_Peaks"] = 1

    hrv = nk.hrv_time((signals, {"sampling_rate": 1000}))

    assert hrv["HRV_MeanNN"].iloc[0] == 1060


def test_rri_input_hrv():
    ecg = nk.ecg_simulate(duration=120, sampling_rate=1000, heart_rate=110, random_state=42)

    _, peaks = nk.ecg_process(ecg, sampling_rate=1000)
    peaks = peaks["ECG_R_Peaks"]
    rri = np.diff(peaks).astype(float)
    rri_time = peaks[1:] / 1000

    rri[3:5] = [np.nan, np.nan]

    ecg_hrv = nk.hrv({"RRI": rri, "RRI_Time": rri_time})

    assert np.isclose(ecg_hrv["HRV_RMSSD"].values[0], 3.526, atol=0.2)


@pytest.mark.parametrize("detrend", ["polynomial", "loess"])
def test_hrv_detrended_rri(detrend):
    ecg = nk.ecg_simulate(duration=120, sampling_rate=1000, heart_rate=110, random_state=42)

    _, peaks = nk.ecg_process(ecg, sampling_rate=1000)
    peaks = peaks["ECG_R_Peaks"]
    rri = np.diff(peaks).astype(float)
    rri_time = peaks[1:] / 1000

    rri_processed, rri_processed_time, _ = nk.intervals_process(
        rri,
        intervals_time=rri_time,
        interpolate=False,
        interpolation_rate=None,
        detrend=detrend,
    )

    ecg_hrv = nk.hrv({"RRI": rri_processed, "RRI_Time": rri_processed_time})

    assert np.isclose(
        ecg_hrv["HRV_RMSSD"].values[0],
        np.sqrt(np.mean(np.square(np.diff(rri_processed)))),
        atol=0.1,
    )


@pytest.mark.parametrize("interpolation_rate", ["from_mean_rri", 1, 4, 10])
def test_hrv_interpolated_rri(interpolation_rate):
    ecg = nk.ecg_simulate(duration=120, sampling_rate=1000, heart_rate=110, random_state=42)

    _, peaks = nk.ecg_process(ecg, sampling_rate=1000)
    peaks = peaks["ECG_R_Peaks"]
    rri = np.diff(peaks).astype(float)
    rri_time = peaks[1:] / 1000

    if interpolation_rate == "from_mean_rri":
        interpolation_rate = 1000 / np.mean(rri)

    rri_processed, rri_processed_time, _ = nk.intervals_process(
        rri,
        intervals_time=rri_time,
        interpolate=True,
        interpolation_rate=interpolation_rate,
    )

    ecg_hrv = nk.hrv({"RRI": rri_processed, "RRI_Time": rri_processed_time})

    assert np.isclose(
        ecg_hrv["HRV_RMSSD"].values[0],
        np.sqrt(np.mean(np.square(np.diff(rri_processed)))),
        atol=0.1,
    )


def test_hrv_missing():
    random_state = 42
    rng = misc.check_random_state(random_state)
    # Download data
    data = nk.data("bio_resting_5min_100hz")
    sampling_rate = 100
    ecg = data["ECG"]

    _, peaks = nk.ecg_process(ecg, sampling_rate=sampling_rate)
    peaks = peaks["ECG_R_Peaks"]

    rri = np.diff(peaks / sampling_rate).astype(float) * 1000
    rri_time = peaks[1:] / sampling_rate

    # remove some intervals and their corresponding timestamps
    missing = rng.choice(len(rri), size=int(len(rri) / 5))
    rri_missing = rri[np.array([i for i in range(len(rri)) if i not in missing])]
    rri_time_missing = rri_time[np.array([i for i in range(len(rri_time)) if i not in missing])]

    orig_hrv = nk.hrv_time(peaks, sampling_rate=sampling_rate)
    miss_only_rri_hrv = nk.hrv_time({"RRI": rri_missing})
    # by providing the timestamps corresponding to each interval
    # we should be able to better estimate the original RMSSD
    # before some intervals were removed
    # (at least for this example signal)
    miss_rri_time_hrv = nk.hrv_time({"RRI": rri_missing, "RRI_Time": rri_time_missing})

    abs_diff_only_rri = np.mean(
        np.abs(
            np.diff(
                [
                    orig_hrv["HRV_RMSSD"].values[0],
                    miss_only_rri_hrv["HRV_RMSSD"].values[0],
                ]
            )
        )
    )
    abs_diff_rri_time = np.mean(
        np.abs(
            np.diff(
                [
                    orig_hrv["HRV_RMSSD"].values[0],
                    miss_rri_time_hrv["HRV_RMSSD"].values[0],
                ]
            )
        )
    )

    assert abs_diff_only_rri > abs_diff_rri_time


@pytest.mark.parametrize("mean_rr", [1000, 600])
def test_hrv_rsa_porges_bohrer_uses_heart_period(mean_rr):
    # Heart period swinging +/- 50 ms at the breathing rate (0.25 Hz) has a
    # respiratory-band variance of 50^2 / 2 = 1250 ms^2, so Porges-Bohrer should be
    # close to ln(1250) whatever the mean heart rate is (see #1230).
    sampling_rate, duration = 1000, 300
    t, beats = 0.5, []
    while t < duration - 1:
        beats.append(t)
        t += (mean_rr - 50 * np.sin(2 * np.pi * 0.25 * t)) / 1000
    rpeaks = np.round(np.array(beats) * sampling_rate).astype(int)
    n = duration * sampling_rate
    peaks = np.zeros(n, dtype=int)
    peaks[rpeaks] = 1
    ecg = pd.DataFrame(
        {
            "ECG_R_Peaks": peaks,
            "ECG_Rate": nk.signal_rate(rpeaks, sampling_rate=sampling_rate, desired_length=n),
        }
    )
    rsp, _ = nk.rsp_process(np.sin(2 * np.pi * 0.25 * np.arange(n) / sampling_rate), sampling_rate=sampling_rate)

    rsa = nk.hrv_rsa(ecg, rsp, sampling_rate=sampling_rate)

    assert rsa["RSA_PorgesBohrer"] == pytest.approx(np.log(1250), abs=0.3)


def test_hrv_rsa():
    data = nk.data("bio_eventrelated_100hz")
    ecg_signals, info = nk.ecg_process(data["ECG"], sampling_rate=100)
    rsp_signals, _ = nk.rsp_process(data["RSP"], sampling_rate=100)

    rsa_feature_columns = [
        "RSA_P2T_Mean",
        "RSA_P2T_Mean_log",
        "RSA_P2T_SD",
        "RSA_P2T_NoRSA",
        "RSA_PorgesBohrer",
        "RSA_Gates_Mean",
        "RSA_Gates_Mean_log",
        "RSA_Gates_SD",
    ]

    rsa_features = nk.hrv_rsa(ecg_signals, rsp_signals, rpeaks=info, sampling_rate=100, continuous=False)

    assert all(key in rsa_feature_columns for key in rsa_features.keys())

    # Test simulate RSP signal warning
    with pytest.warns(misc.NeuroKitWarning, match=r"RSP signal not found. For this.*"):
        nk.hrv_rsa(ecg_signals, rpeaks=info, sampling_rate=100, continuous=False)

    with pytest.warns(misc.NeuroKitWarning, match=r"RSP signal not found. For this time.*"):
        nk.hrv_rsa(
            ecg_signals,
            pd.DataFrame(),
            rpeaks=info,
            sampling_rate=100,
            continuous=False,
        )

    # Test missing rsp onsets/centers
    with pytest.warns(misc.NeuroKitWarning, match=r"Couldn't find rsp cycles onsets and centers.*"):
        rsp_signals["RSP_Peaks"] = 0
        _ = nk.hrv_rsa(ecg_signals, rsp_signals, rpeaks=info, sampling_rate=100, continuous=False)


def test_hrv_rsa_short_signals_and_methods(recwarn):
    # Short signals (5s, 10s, 20s, 33s) should not crash bio_process(), hrv(), or hrv_rsa()
    for dur in [5, 10, 20, 33]:
        ecg = nk.ecg_simulate(duration=dur, sampling_rate=100, random_state=42)
        rsp = nk.rsp_simulate(duration=dur, sampling_rate=100, random_state=42)
        bio_df, _ = nk.bio_process(ecg=ecg, rsp=rsp, sampling_rate=100)
        assert {"RSA_P2T", "RSA_Gates"}.issubset(bio_df.columns)
        assert len(bio_df) == dur * 100

    # bio_process on < 32s should not emit the Gates 32s warning
    gates_warnings = [w for w in recwarn.list if "shorter than the duration of the window" in str(w.message)]
    assert len(gates_warnings) == 0

    # Direct hrv_rsa(continuous=False) on 20s and 8s signals returns NaN dicts cleanly with warnings
    ecg20, info20 = nk.ecg_process(nk.ecg_simulate(duration=20, sampling_rate=100, random_state=42), sampling_rate=100)
    rsp20, _ = nk.rsp_process(nk.rsp_simulate(duration=20, sampling_rate=100, random_state=42), sampling_rate=100)
    with pytest.warns(misc.NeuroKitWarning, match="shorter than the duration of the window"):
        res20 = nk.hrv_rsa(ecg20, rsp20, info20, sampling_rate=100, continuous=False)
    assert np.isnan(res20["RSA_Gates_Mean"])

    # Method selection & Gates window_number < 4
    ecg60, info60 = nk.ecg_process(nk.ecg_simulate(duration=60, sampling_rate=100, random_state=42), sampling_rate=100)
    rsp60, _ = nk.rsp_process(nk.rsp_simulate(duration=60, sampling_rate=100, random_state=42), sampling_rate=100)

    p2t_only = nk.hrv_rsa(ecg20, rsp20, info20, sampling_rate=100, method="p2t", continuous=False)
    assert set(p2t_only.keys()) == {"RSA_P2T_Mean", "RSA_P2T_Mean_log", "RSA_P2T_SD", "RSA_P2T_NoRSA"}

    pb_only = nk.hrv_rsa(ecg60, rpeaks=info60, sampling_rate=100, method="porgesbohrer", continuous=False)
    assert list(pb_only.keys()) == ["RSA_PorgesBohrer"] and np.isfinite(pb_only["RSA_PorgesBohrer"])

    gates_w2 = nk.hrv_rsa(ecg60, rpeaks=info60, sampling_rate=100, method="gates", window_number=2, continuous=False)
    assert set(gates_w2.keys()) == {"RSA_Gates_Mean", "RSA_Gates_Mean_log", "RSA_Gates_SD"}
    gates_cont = nk.hrv_rsa(ecg60, rpeaks=info60, sampling_rate=100, method="gates", window_number=2, continuous=True)
    assert list(gates_cont.columns) == ["RSA_Gates"] and len(gates_cont) == len(ecg60)

    combo = nk.hrv_rsa(ecg60, rsp60, info60, sampling_rate=100, method=["p2t", "pb"], continuous=False)
    assert "RSA_P2T_Mean" in combo and "RSA_PorgesBohrer" in combo and "RSA_Gates_Mean" not in combo

    # Too few R-peaks (< 2), < 10s PB warning, and continuous=True with missing RSP peaks
    ecg8, info8 = nk.ecg_process(nk.ecg_simulate(duration=8, sampling_rate=100, random_state=42), sampling_rate=100)
    with pytest.warns(misc.NeuroKitWarning, match="too short for Porges-Bohrer"):
        assert np.isnan(nk.hrv_rsa(ecg8, rpeaks=info8, sampling_rate=100, method="pb", continuous=False)["RSA_PorgesBohrer"])

    rsp_empty = rsp20.copy()
    rsp_empty["RSP_Peaks"] = 0
    empty_cont = nk.hrv_rsa(ecg20, rsp_empty, info20, sampling_rate=100, method=["all"], continuous=True, verbose=False)
    assert list(empty_cont.columns) == ["RSA_P2T", "RSA_Gates"] and empty_cont.isna().all().all()

    few_df = ecg20.copy()
    few_df["ECG_R_Peaks"] = 0
    with pytest.warns(misc.NeuroKitWarning, match="Too few R-peaks"):
        assert np.isnan(nk.hrv_rsa(few_df, rsp20, rpeaks=[50], sampling_rate=100)["RSA_P2T_Mean"])
    assert len(nk.hrv_rsa(few_df, rsp20, rpeaks=[50], sampling_rate=100, continuous=True, verbose=False)) == len(few_df)

    with pytest.raises(ValueError, match="does not support continuous=True"):
        nk.hrv_rsa(ecg60, rsp60, info60, sampling_rate=100, method="porgesbohrer", continuous=True)
    with pytest.raises(ValueError, match="'method' should be one of"):
        nk.hrv_rsa(ecg60, rsp60, info60, sampling_rate=100, method="unknown")
    with pytest.raises(ValueError, match="window_number"):
        nk.hrv_rsa(ecg60, rpeaks=info60, sampling_rate=100, method="gates", window_number=1)


def test_hrv_nonlinear_fragmentation():
    # https://github.com/neuropsychology/NeuroKit/issues/344
    from neurokit2.hrv.hrv_nonlinear import _hrv_nonlinear_fragmentation

    edge_rri = np.array([888.0, 1262.0, 1290.0, 1274.0, 1300.0, 1244.0, 1266.0])
    test_out = {}

    _hrv_nonlinear_fragmentation(edge_rri, out=test_out)
    assert test_out == {
        "IALS": 0.8333333333333334,
        "PAS": 1.0,
        "PIP": 0.5714285714285714,
        "PSS": 1.0,
    }


def test_hrv_symbolic_classify():
    """Unit test for _hrv_symbolic_classify — verifies the bug-fix that [a,b,a] is 2UV not 1V."""
    a, b = 0, 1

    # 0V: all equal
    result = _hrv_symbolic_classify(np.array([[a, a, a]]))
    assert result["0V"] == 1.0
    assert result["1V"] == result["2LV"] == result["2UV"] == 0.0

    # 1V: one adjacent change (a==b, b!=c)
    result = _hrv_symbolic_classify(np.array([[a, a, b]]))
    assert result["1V"] == 1.0

    # 1V: one adjacent change (a!=b, b==c)
    result = _hrv_symbolic_classify(np.array([[a, b, b]]))
    assert result["1V"] == 1.0

    # 2UV: [a, b, a] — two changes, non-monotone (peak/valley); the critical bug case
    result = _hrv_symbolic_classify(np.array([[a, b, a]]))
    assert result["2UV"] == 1.0, "[a,b,a] must be 2UV, not 1V"
    assert result["1V"] == 0.0

    # 2LV: monotone increasing [0, 1, 2]
    result = _hrv_symbolic_classify(np.array([[0, 1, 2]]))
    assert result["2LV"] == 1.0

    # 2LV: monotone decreasing [2, 1, 0]
    result = _hrv_symbolic_classify(np.array([[2, 1, 0]]))
    assert result["2LV"] == 1.0

    # 2UV: non-monotone with two changes [0, 2, 1]
    result = _hrv_symbolic_classify(np.array([[0, 2, 1]]))
    assert result["2UV"] == 1.0


def test_hrv_symbolic():
    """Integration test: correct columns, values in [0,1], each family group sums to 1."""
    ecg = nk.ecg_simulate(duration=60, sampling_rate=250, heart_rate=70, random_state=42)
    _, peaks = nk.ecg_process(ecg, sampling_rate=250)
    peaks = peaks["ECG_R_Peaks"]

    HRV_Symbolic = nk.hrv_symbolic(peaks)

    expected_columns = [
        "HRV_Symbolic_EqualProb4_0V",
        "HRV_Symbolic_EqualProb4_1V",
        "HRV_Symbolic_EqualProb4_2LV",
        "HRV_Symbolic_EqualProb4_2UV",
    ]
    assert list(HRV_Symbolic.columns) == expected_columns

    values = HRV_Symbolic.iloc[0].values
    assert np.all(values >= 0.0) and np.all(values <= 1.0)

    # Each group of 4 families (0V+1V+2LV+2UV) must sum to ~1.0
    for start in range(0, len(values), 4):
        group_sum = values[start : start + 4].sum()
        assert np.isclose(group_sum, 1.0, atol=1e-9), f"Family group at col {start} sums to {group_sum}"


@pytest.mark.parametrize("steps, expected", [([160] + [-8] * 20, 1 / 21), ([8, -8], 1), ([8] * 4 + [-8] * 4, 0)])
def test_hrv_fragmentation_pss_interval_weighting(steps, expected):
    from neurokit2.hrv.hrv_nonlinear import _hrv_nonlinear_fragmentation

    rri = np.r_[800, 800 + np.cumsum(np.tile(steps, 30))]
    result = _hrv_nonlinear_fragmentation(rri, out={})
    assert result["PSS"] == pytest.approx(expected)


def test_hrv_nonlinear_pss_interval_weighting():
    rri = np.r_[800, 800 + np.cumsum(np.tile([160] + [-8] * 20, 30))]
    result = nk.hrv_nonlinear({"RRI": rri})
    assert result.loc[0, "HRV_PSS"] == pytest.approx(1 / 21)
