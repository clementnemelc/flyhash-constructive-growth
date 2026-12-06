"""Download MNIST (OpenML mnist_784, version 1) and save it as data/raw/mnist_784.npz.

    python get_data.py

The experiments read X (70,000 x 784, uint8, pixels 0-255 unscaled) and y (uint8 labels).
The check is on the array contents, not on the .npz bytes (np.savez writes a timestamp
into the zip, so the file hash changes between saves even when the data do not).
An existing file whose arrays match is left alone.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "raw" / "mnist_784.npz"
SHA256 = {  # sha256 of np.ascontiguousarray(a).tobytes()
    "X": "5b92582eb909c82a9bfefcd44acbe9233be3eb5b419a44cf211022ad2bf4bf96",
    "y": "671ff9d70b4811116d55c3dd479efa7a981e2e62753ef7a6d5c15fea81e63d27",
}


def digests(arrays):
    return {k: hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest() for k in SHA256}


def main():
    if OUT.exists():
        with np.load(OUT) as z:
            if digests(z) == SHA256:
                print("ok (already present)", OUT.relative_to(ROOT))
                return
        print("existing file does not match; downloading again")
    from sklearn.datasets import fetch_openml
    print("downloading OpenML mnist_784 v1 (about 15 MB) ...", flush=True)
    d = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                     data_home=ROOT / "data" / "openml_cache")
    arrays = {"X": d.data.astype(np.uint8), "y": d.target.astype(np.uint8)}
    got = digests(arrays)
    if got != SHA256:
        sys.exit(f"checksum mismatch: {got}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **arrays)
    print("ok", OUT.relative_to(ROOT), arrays["X"].shape)


if __name__ == "__main__":
    main()
