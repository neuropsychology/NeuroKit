import functools
import math

import numpy as np
import pandas as pd

from ..misc import check_random_state
from .utils_complexity_ordinalpatterns import complexity_ordinalpatterns
from .utils_complexity_symbolize import complexity_symbolize


def complexity_lempelziv(
    signal,
    delay=1,
    dimension=2,
    permutation=False,
    symbolize="mean",
    normalize="asymptotic",
    n_random=None,
    random_state=None,
    **kwargs,
):
    """**Lempel-Ziv Complexity (LZC, PLZC and MSLZC)**

    Computes Lempel-Ziv Complexity (LZC) to quantify the regularity of the signal, by scanning
    symbolic sequences for new patterns, increasing the complexity count every time a new sequence
    is detected. Regular signals have a lower number of distinct patterns and thus have low LZC
    whereas irregular signals are characterized by a high LZC. While often being interpreted as a
    complexity measure, LZC was originally proposed to reflect randomness (Lempel and Ziv, 1976).

    The signal is first converted into a sequence of symbols (by default, 0 and 1 for the values
    below and above the mean), which is then parsed from left to right into words: each word is the
    shortest part of the rest of the sequence that cannot be copied from what precedes it (the LZ76
    parsing, as computed by Kaspar and Schuster, 1987). The number of words *c* is the raw
    complexity, which is then normalized for the length of the sequence (see ``normalize``).

    Permutation Lempel-Ziv Complexity (**PLZC**) combines LZC with :func:`permutation <entropy_permutation>`.
    A sequence of symbols is generated from the permutations observed in the :func:`time-delay
    embedding <complexity_embedding>`, and LZC is computed over it.

    Multiscale (Permutation) Lempel-Ziv Complexity (**MSLZC** or **MSPLZC**) combines permutation
    LZC with the :func:`multiscale approach <entropy_multiscale>`. It first performs a
    :func:`coarse-graining <complexity_coarsegraining>` procedure to the original time series.

    **LZC in consciousness science.** LZC is one of the most widely used markers of the level of
    consciousness. Applied to the EEG response to transcranial magnetic stimulation, it is the core
    of the Perturbational Complexity Index (PCI; Casali et al., 2013), which separates wakefulness
    from sleep, anaesthesia and disorders of consciousness. Applied to spontaneous activity, LZC
    decreases during propofol anaesthesia (Schartner et al., 2015) and NREM sleep (Schartner et
    al., 2017b), and increases in altered states induced by ketamine, LSD and psilocybin, in
    proportion to the reported intensity of the experience (Schartner et al., 2017a). Note that
    these studies binarize the amplitude envelope of the signal (e.g.,
    ``np.abs(scipy.signal.hilbert(signal))``) rather than the signal itself, and normalize by a
    shuffled copy of the sequence (``normalize="shuffle"``).

    **Barnett's fLZc.** `fLZc <https://github.com/lcbarnett/fLZc>`_ is a C library (with a MATLAB
    interface) by Lionel Barnett (University of Sussex) that computes the LZ76 and LZ78
    complexities, wrapped for Python by Romy Beauté (`fLZc_python
    <https://github.com/romybeaute/fLZc_python>`_). Its LZ76 count is identical to the one of
    NeuroKit, but it binarizes the signal at its median and normalizes by random sequences of the
    same length, which ``symbolize="median", normalize="random"`` reproduces.

    Parameters
    ----------
    signal : Union[list, np.array, pd.Series]
        The signal (i.e., a time series) in the form of a vector of values.
    delay : int
        Time delay (often denoted *Tau* :math:`\\tau`, sometimes referred to as *lag*) in samples.
        See :func:`complexity_delay` to estimate the optimal value for this parameter. Only used
        when ``permutation=True``.
    dimension : int
        Embedding Dimension (*m*, sometimes referred to as *d* or *order*). See
        :func:`complexity_dimension` to estimate the optimal value for this parameter. Only used
        when ``permutation=True``
    permutation : bool
        If ``True``, will return PLZC.
    symbolize : str
        Only used when ``permutation=False``. Method to convert a continuous signal input into a
        symbolic (discrete) signal. By default, assigns 0 and 1 to values below and above the mean.
        ``"median"`` (as in fLZc) balances the two symbols, so that the index does not depend on the
        skewness of the distribution of the values. Can be ``None`` to skip the process (in case the
        input is already discrete). See :func:`complexity_symbolize` for details.
    normalize : str
        How the number of words *c* of a sequence of *n* symbols, out of *a* possible symbols (2 for
        a binarized signal, the number of bins, or *m*! for PLZC), is normalized:

        * ``"asymptotic"`` (default): *c* divided by :math:`n / log_a(n)`, the number of words of
          random sequences as *n* tends to infinity (Lempel and Ziv, 1976; Kaspar and Schuster,
          1987). This is the classic normalization, but it converges slowly: random binary
          sequences give about 1.19 for 100 symbols, 1.07 for 1,000 and 1.03 for 10,000 (and values
          below 1 with many possible symbols). LZC therefore depends on the length of the signal,
          which matters when comparing signals of different lengths, or across the scales of MSLZC
          (coarse-graining shortens the signal).
        * ``"random"``: *c* divided by the average number of words of random sequences (each
          symbol drawn independently and uniformly) of the same length and number of possible
          symbols, which therefore give 1 at any length. This is the normalization of fLZc (see
          above). The random sequences are generated with a fixed seed, so the result is
          reproducible, and their average is computed once for each length and number of symbols.
        * ``"shuffle"``: *c* divided by the average number of words of shuffled copies of the signal,
          symbolized in the same way (Schartner et al., 2015). Unlike ``"random"``, this reference
          keeps the proportions of the symbols, so the index only reflects their order. For PLZC,
          it is also the only reference that gives 1 for white noise: the successive ordinal
          patterns of a signal are not independent (each one shares *m* - 1 values with the next),
          so white noise gives a PLZC of only about 0.55 to 0.7 with the two other normalizations.
        * ``None``: the raw number of words *c*.

        ``True`` and ``False`` are accepted as ``"asymptotic"`` and ``None``.
    n_random : int
        Number of random sequences (``normalize="random"``) or shuffled copies
        (``normalize="shuffle"``) to average. If ``None`` (default), enough to add up to 100,000
        symbols, with a minimum of 10.
    random_state : None, int, numpy.random.RandomState or numpy.random.Generator
        Seed for the shuffled copies (``normalize="shuffle"``), and for the ``"kmeans"``
        symbolization. See :func:`.misc.check_random_state` for further information.
    **kwargs
        Other arguments to be passed to :func:`complexity_ordinalpatterns` (if
        ``permutation=True``) or :func:`complexity_symbolize`.

    Returns
    ----------
    lzc : float
        Lempel Ziv Complexity (LZC) of the signal.
    info : dict
        A dictionary containing additional information regarding the parameters used
        to compute LZC, including the number of words (``"Complexity_Kolmogorov"``), the number
        of possible symbols (``"Alphabet"``) and, for ``normalize="random"`` or ``"shuffle"``, the
        average number of words of the reference sequences (``"Complexity_Reference"``).

    See Also
    --------
    .complexity_symbolize, .complexity_ordinalpatterns, .entropy_permutation,

    Examples
    ----------
    .. ipython:: python

      import neurokit2 as nk

      signal = nk.signal_simulate(duration=2, sampling_rate=200, frequency=[5, 6], noise=0.5)

      # LZC
      lzc, info = nk.complexity_lempelziv(signal)
      lzc

      # PLZC
      plzc, info = nk.complexity_lempelziv(signal, delay=1, dimension=3, permutation=True)
      plzc

    .. ipython:: python

      # Normalized by random sequences, as in fLZc (Barnett)
      lzc, info = nk.complexity_lempelziv(signal, symbolize="median", normalize="random")
      lzc

      # Normalized by shuffled copies of the signal (Schartner et al., 2015)
      lzc, info = nk.complexity_lempelziv(signal, normalize="shuffle", random_state=42)
      lzc

    .. ipython:: python

      # MSLZC
      @savefig p_complexity_lempelziv1.png scale=100%
      mslzc, info = nk.entropy_multiscale(signal, method="LZC", show=True)
      @suppress
      plt.close()

    .. ipython:: python

      # MSPLZC
      @savefig p_complexity_lempelziv2.png scale=100%
      msplzc, info = nk.entropy_multiscale(signal, method="LZC", permutation=True, show=True)
      @suppress
      plt.close()

    References
    ----------
    * Lempel, A., & Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on
      information theory, 22(1), 75-81.
    * Nagarajan, R. (2002). Quantifying physiological data with Lempel-Ziv complexity-certain
      issues. IEEE Transactions on Biomedical Engineering, 49(11), 1371-1373.
    * Kaspar, F., & Schuster, H. G. (1987). Easily calculable measure for the complexity of
      spatiotemporal patterns. Physical Review A, 36(2), 842.
    * Zhang, Y., Hao, J., Zhou, C., & Chang, K. (2009). Normalized Lempel-Ziv complexity and
      its application in bio-sequence analysis. Journal of mathematical chemistry, 46(4), 1203-1212.
    * Bai, Y., Liang, Z., & Li, X. (2015). A permutation Lempel-Ziv complexity measure for EEG
      analysis. Biomedical Signal Processing and Control, 19, 102-114.
    * Borowska, M. (2021). Multiscale Permutation Lempel-Ziv Complexity Measure for Biomedical
      Signal Analysis: Interpretation and Application to Focal EEG Signals. Entropy, 23(7), 832.
    * Barnett, L. (2020). fLZc: Fast Lempel-Ziv complexity library in C, with MATLAB interface.
      https://github.com/lcbarnett/fLZc
    * Casali, A. G., Gosseries, O., Rosanova, M., Boly, M., Sarasso, S., Casali, K. R., ... &
      Massimini, M. (2013). A theoretically based index of consciousness independent of sensory
      processing and behavior. Science Translational Medicine, 5(198), 198ra105.
    * Schartner, M., Seth, A., Noirhomme, Q., Boly, M., Bruno, M. A., Laureys, S., & Barrett, A.
      (2015). Complexity of multi-dimensional spontaneous EEG decreases during propofol induced
      general anaesthesia. PloS one, 10(8), e0133532.
    * Schartner, M. M., Carhart-Harris, R. L., Barrett, A. B., Seth, A. K., & Muthukumaraswamy,
      S. D. (2017a). Increased spontaneous MEG signal diversity for psychoactive doses of
      ketamine, LSD and psilocybin. Scientific Reports, 7(1), 46421.
    * Schartner, M. M., Pigorini, A., Gibbs, S. A., Arnulfo, G., Sarasso, S., Barnett, L., ... &
      Barrett, A. B. (2017b). Global and local complexity of intracranial EEG decreases during
      NREM sleep. Neuroscience of Consciousness, 2017(1), niw022.

    """

    # Sanity checks
    if isinstance(signal, (np.ndarray, pd.DataFrame)) and signal.ndim > 1:
        raise ValueError("Multidimensional inputs (e.g., matrices or multichannel data) are not supported yet.")
    if normalize is True:
        normalize = "asymptotic"
    elif normalize is False:
        normalize = None
    if normalize not in ["asymptotic", "random", "shuffle", None]:
        raise ValueError("`normalize` must be 'asymptotic', 'random', 'shuffle' or None.")

    # Store parameters
    info = {"Permutation": permutation, "Normalize": normalize}
    if permutation:
        info["Dimension"] = dimension
        info["Delay"] = delay

    rng = check_random_state(random_state)
    symbolic, info_patterns = _complexity_lempelziv_symbolize(signal, delay, dimension, permutation, symbolize, rng, **kwargs)
    info.update(info_patterns)

    # Count using the lempelziv algorithm
    c, n = _complexity_lempelziv_count(symbolic)
    info["Complexity_Kolmogorov"] = c
    info["Alphabet"] = _complexity_lempelziv_alphabet(symbolic, dimension, permutation, symbolize, **kwargs)

    if n == 0:
        return np.nan, info
    if n_random is None:
        n_random = max(10, math.ceil(100_000 / n))

    # Normalize
    if normalize == "asymptotic":
        # Random sequences of a symbols have about n / log_a(n) words as n tends to infinity
        lzc = c * math.log(n) / (math.log(info["Alphabet"]) * n)
    elif normalize == "random":
        info["Complexity_Reference"] = _complexity_lempelziv_random(n, info["Alphabet"], n_random)
        lzc = c / info["Complexity_Reference"]
    elif normalize == "shuffle":
        # Shuffled copies of the signal, symbolized in the same way (for the ordinal patterns, the
        # successive patterns of a shuffled signal are those of white noise)
        signal = np.asarray(signal)
        counts = [
            _complexity_lempelziv_count(
                _complexity_lempelziv_symbolize(
                    rng.permutation(signal), delay, dimension, permutation, symbolize, rng, **kwargs
                )[0]
            )[0]
            for _ in range(n_random)
        ]
        info["Complexity_Reference"] = np.mean(counts)
        lzc = c / info["Complexity_Reference"]
    else:
        lzc = float(c)

    return lzc, info


# =============================================================================
# Utilities
# =============================================================================
def _complexity_lempelziv_symbolize(signal, delay, dimension, permutation, symbolize, rng, **kwargs):
    """Sequence of symbols (and the information on the ordinal patterns, for PLZC)."""
    if permutation:
        # Permutation on the signal (i.e., converting to ordinal pattern).
        _, info = complexity_ordinalpatterns(signal, delay=delay, dimension=dimension, **kwargs)
        return info["Uniques"], info
    return complexity_symbolize(signal, method=symbolize, random_state=rng, **kwargs), {}


def _complexity_lempelziv_alphabet(symbolic, dimension, permutation, symbolize, **kwargs):
    """Number of possible symbols: m! ordinal patterns, 2 for the binarizations, the number of bins
    for the binnings, or the number of distinct symbols of an input that is already discrete (at
    least the number of distinct symbols, and at least 2)."""
    observed = len(np.unique(np.asarray(symbolic)))
    if permutation:
        possible = math.factorial(dimension)
    elif isinstance(symbolize, str) and symbolize.lower() in ["a", "mean", "median", "b", "c", "sign", "d", "r"]:
        possible = 2
    elif isinstance(symbolize, int):
        possible = symbolize
    elif isinstance(symbolize, str):
        possible = kwargs.get("c", 3)  # Default number of bins of complexity_symbolize()
    else:
        possible = observed
    return max(possible, observed, 2)


def _complexity_lempelziv_count(symbolic):
    """Number of words of the LZ76 parsing (Lempel & Ziv, 1976), and the length of the sequence."""
    string = _complexity_lempelziv_string(symbolic)
    return _complexity_lempelziv_parse(string), len(string)


def _complexity_lempelziv_string(symbolic):
    """One character per symbol, whatever their values (e.g., the indices of the ordinal patterns,
    which can exceed 9 and would otherwise be written with several digits)."""
    _, codes = np.unique(np.asarray(symbolic), return_inverse=True)
    return "".join(map(chr, codes.ravel()))


def _complexity_lempelziv_parse(string):
    """Number of words of the LZ76 parsing of a string.

    Each word is the shortest part of the rest of the sequence that cannot be copied from what
    precedes its last symbol (the copy can overlap the word itself). The word is extended one
    symbol at a time while it has a copy, and the earliest copy of the extended word cannot start
    before the earliest copy of the word, so the search resumes from there. It uses Python's
    substring search, which runs in C, instead of comparing one symbol at a time in a loop.
    """
    n = len(string)
    c, p = 0, 0  # number of words, start of the current word
    while p < n:
        k = 1  # length of the current word
        q = string.find(string[p], 0, p)  # start of the earliest copy of the word
        while q != -1:
            k += 1
            if p + k > n:
                break
            # The copy must end before the last symbol of the word (index p + k - 1)
            if string[q + k - 1] != string[p + k - 1]:
                q = string.find(string[p : p + k], q + 1, p + k - 1)
        c += 1
        p += k
    return c


@functools.lru_cache(maxsize=128)
def _complexity_lempelziv_random(n, alphabet, n_random):
    """Average number of words of random sequences (independent and uniformly distributed symbols)
    of length n, with a seed that depends on the length and the number of symbols only."""
    rng = np.random.default_rng([n, alphabet])
    counts = [_complexity_lempelziv_count(rng.integers(0, alphabet, n))[0] for _ in range(n_random)]
    return float(np.mean(counts))
