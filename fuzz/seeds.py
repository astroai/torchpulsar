"""Small files to begin with: `python fuzz/seeds.py FOLDER`."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))

from test_recordings import KINDS, filterbank, numbers, psrfits

folder = pathlib.Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
for bits, signed in KINDS:
    array = numbers((12, 2, 8), bits, signed=signed)
    (folder / f"{bits}{signed}.fil").write_bytes(filterbank(array, bits, signed=int(signed), tstart=59000.0))
    if (bits, signed) != (16, False):
        psrfits(folder / f"{bits}{signed}.fits", array, bits, 3, signed=signed, zero=0.5)
psrfits(folder / "folded.fits", numbers((3, 2, 4, 8), 16, signed=True), 16, 3)
