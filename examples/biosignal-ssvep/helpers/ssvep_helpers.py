""" Local functions for SSVEP examples """

from mne import create_info
from mne.io import RawArray
import numpy as np
import pooch

from pyriemann.utils._data import get_data_path

# Original files of https://doi.org/10.5281/zenodo.25754646, hosted on NEMAR
DATASET_URL = "https://data.nemar.org/nm000123/v2.0.0/sourcedata/"

# SHA256
SSVEP_HASHES = {
    "subject01_run1_raw.fif":
        "5fa7d1379f306d49fa6f5012055f85b3f4ed08123bd38569c492fcd572638d8e",
    "subject01_run2_raw.fif":
        "c2b4c67a114bca0e0568a33b7ae550446458d86383b9c264aaebbb127b65a081",
    "subject02_run1_raw.fif":
        "9c713066336feadfadd2a9b9c0b4a15efb2f5ef36500fd60f64c043ed5c38968",
    "subject02_run2_raw.fif":
        "476735c412b90a7c242a7b8880244bd1a3447a58d7b1c9e0690d2b711a33e636",
    "subject03_run1_raw.fif":
        "4cda749083e9dcf6fe90700c2d42f0d34361e425950612c78164c35a12a1d8f4",
    "subject03_run2_raw.fif":
        "a21ca836a7349a2c1c3ffdbc93340bc604f64e40ac76e631dfe8cc080c2b5d8d",
    "subject04_run1_raw.fif":
        "f471c9f180bd56e1ab2f39bd66c0a5bfecf5c9835d2ed42331d26abb74d987bb",
    "subject04_run2_raw.fif":
        "a46c296a751fa7208e1ef5460c7b2e2a755ac46bce11207c45cbf6b81d419e54",
    "subject05_run1_raw.fif":
        "31b2522e80806eb125a9c0007ffcaadfad05d3373b8dace126530780a982c0f7",
    "subject05_run2_raw.fif":
        "cb65a77bb9eab17c8c8ae046647a0fa87239ab992bcff8611886e95987499ac8",
    "subject06_run1_raw.fif":
        "4bf19140ce10fe71e66910ae2931a84620c0a48b51501d9eb19fafe985ff369f",
    "subject06_run2_raw.fif":
        "fa6ec90a8cb24be65cac77e20239f007a1803ec0785c0da4637cd76709b0e837",
    "subject07_run2_raw.fif":
        "e53ba951a619c38be65643b980da2fc64c847a79448c45449381115a69325bf5",
    "subject07_run3_raw.fif":
        "0d25469b9a5edb148cfebc64fbf57b94a4bb0e2bcee447e6f9a47678e36a5c59",
    "subject08_run1_raw.fif":
        "ede1211f96fcdc47c13240cd2d775c05e065625d33ce6962278869e950d25783",
    "subject08_run2_raw.fif":
        "828061c71bcb432d641459c205df05117e4dbf264a8c0fd22dc880b60242c74b",
    "subject09_run1_raw.fif":
        "2929275cb702221b5776f2c5d02f6e4aad667d378a8d9d7da6b6356b558fbe8e",
    "subject09_run2_raw.fif":
        "21d6acaf02b0974f3b259d937d47a74c8ca21d87959a28868bfd8165b41d919f",
    "subject10_run1_raw.fif":
        "c72b9b522b74752f48736b62945fe3ca16572768677c8467f86c1a8983aea92a",
    "subject10_run2_raw.fif":
        "f9bdd40811a550b0ed7204718b4ee1cc70eff0fc2d0731f1dc49efc6ab499177",
    "subject10_run3_raw.fif":
        "c92e72a6864830ea536c309b60b105802e8c3db2f99a94773e2a69cee1396c99",
    "subject10_run4_raw.fif":
        "bac11864f502a669603c3e2e19f9152595f4148d288718d55a3f25da2a6eb535",
    "subject11_run1_raw.fif":
        "c0ff31f124fbd47e6c81417596e4031a0624da883ebbf01ff2db3553af53d9e9",
    "subject11_run2_raw.fif":
        "15ba55e45d5ec05ea8655956b62e523cd782747bb86122ff5d99b3b6f082825b",
    "subject12_run1_raw.fif":
        "bf23a982b13b9c47fbf8f2efdb822b0f5cc66344a24dff6bfbfd30018d25629f",
    "subject12_run2_raw.fif":
        "72c309fa92b0860363367cbb2cab520fcc4328d2e76e40e713c8f1e168be9dde",
    "subject12_run3_raw.fif":
        "9239b0998de0091aa05c8a532958fe2f266c21cecbf800edbd0d0d549cbda8d4",
    "subject12_run4_raw.fif":
        "642f336add15273b9fd2677b8e91bbd7138dff9db357cff61d6196e09b06afab",
    "subject12_run5_raw.fif":
        "a757268ba9ddaf683105351f2a884b556815b1948cd56dd5a8288072bc622eee",
}


def download_data(subject=1, session=1):
    """Download data for SSVEP examples

    Parameters
    ----------
    subject : int, default=1
        Subject id
    session : int, default=1
        Session number

    Returns
    -------
    destination : str
        Path to downloaded data
    """
    fname = f"subject{subject:02d}_run{session + 1}_raw.fif"
    return pooch.retrieve(
        url=f"{DATASET_URL}{fname}",
        known_hash=SSVEP_HASHES[fname],
        fname=fname,
        path=get_data_path("ssvep"),
    )


def bandpass_filter(raw, l_freq, h_freq, method="iir", verbose=False):
    """ Band-pass filter a signal using MNE """
    return raw.copy().filter(
        l_freq=l_freq,
        h_freq=h_freq,
        method=method,
        verbose=verbose
    ).get_data()


def extend_signal(raw, frequencies, freq_band):
    """ Extend a signal with filter bank using MNE """
    raw_ext = np.vstack([
        bandpass_filter(raw, l_freq=f - freq_band, h_freq=f + freq_band)
        for f in frequencies
    ])

    info = create_info(
        ch_names=sum(
            list(map(lambda f: [
                ch + "-" + str(f) + "Hz"
                for ch in raw.ch_names
            ], frequencies)), []
        ),
        ch_types=["eeg"] * len(raw.ch_names) * len(frequencies),
        sfreq=int(raw.info["sfreq"])
    )

    return RawArray(raw_ext, info)
