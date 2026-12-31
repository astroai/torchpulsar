"""Small files to begin with: `python fuzz/seeds.py FOLDER`."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))

from files import INF, breakthrough, dada, filterbank, guppi, mark4, mark5b, numbers, pfd, psrfits, vdif

folder = pathlib.Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
for bits, signed in [(1, False), (2, False), (4, False), (8, False), (8, True), (16, False), (16, True), (32, False)]:
    array = numbers((12, 2, 8), bits, signed=signed)
    (folder / f"{bits}{signed}.fil").write_bytes(filterbank(array, bits, signed=int(signed), tstart=59000.0))
    if bits >= 8:
        for i, more in enumerate([{"chunks": (5, 1, 8)}, {"chunks": (4, 2, 3), "codec": "gzip"}, {"codec": None}]):
            breakthrough(folder / f"{bits}{signed}{i}.h5", array, tstart=59000.0, **more)
    if (bits, signed) != (16, False):
        psrfits(folder / f"{bits}{signed}.fits", array, bits, 3, signed=signed, zero=0.5)
psrfits(folder / "folded.fits", numbers((3, 2, 4, 8), 16, signed=True), 16, 3)
for bits in (2, 4, 8, 16):
    array = numbers((64, 2, 4, 2), bits, signed=True)
    array = array.astype("i1") if bits < 8 else array
    for i, more in enumerate([{}, {"lost": (1,)}, {"overlap": 8}, {"by_time": True, "PKTFMT": "SIMPLE"}]):
        (folder / f"{bits}{i}.raw").write_bytes(guppi(array[: 48 + more.get("overlap", 0)], bits, 16, **more))
    if bits >= 8:
        for order in (None, "TPF"):
            (folder / f"{bits}{order}.dada").write_bytes(dada(array, bits, order))
    if bits == 16:
        continue
    array = numbers((64, 2, 4, 2), bits)
    for i, more in enumerate([{}, {"lost": [(1, 0)]}, {"invalid": [(2, 1)], "edv": 1}, {"legacy": True}]):
        (folder / f"{bits}{i}.vdif").write_bytes(vdif(array, bits, 16, 2, **more))
for bits, tracks, fan in [(1, 16, 4), (2, 16, 2)]:
    data = mark4(numbers((20000 * fan * 3, 1, tracks // fan // bits), bits), tracks, fan, bits, lost=(1,))
    (folder / f"{bits}.m4").write_bytes(data[: 2 * 40000 + 320])
    (folder / f"{bits}.m5b").write_bytes(mark5b(numbers((80000 // bits // 8 * 4, 1, 8), bits), bits, 2, lost=(1,)))
(folder / "a.inf").write_text(INF)
for order in "<>":
    data = pfd(np.arange(3 * 4 * 8.0).reshape(3, 4, 8), np.arange(3 * 4 * 7.0).reshape(3, 4, 7), order=order)
    (folder / f"{'little' if order == '<' else 'big'}.pfd").write_bytes(data)
