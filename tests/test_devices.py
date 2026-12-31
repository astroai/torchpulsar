"""Files whose tensors are on other devices. For JAX, a second device of the CPU stands for a GPU."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import torchpulsar
from files import DEVICES, filterbank, numbers, psrfits, same

JAX = """
import pickle
import sys

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

import torchpulsar

search, table, new = sys.argv[1:]
wanted = torchpulsar.open(search, "numpy")
second = jax.devices()[1]
for device in ("cpu:1", second):
    file = torchpulsar.open(search, "jax", device)
    for file in (file, pickle.loads(pickle.dumps(file))):
        for x in (file[3:90, 0], file.crops([5, 0], (7,), scaled=True), next(file.blocks(50))[1]):
            assert x.devices() == {second}
        assert np.array_equal(file[3:90, 0], wanted[3:90, 0])
        assert np.array_equal(file.crops([5, 0], (7,)), wanted.crops([5, 0], (7,)))

halves = NamedSharding(jax.make_mesh((2,), ("time",)), PartitionSpec("time"))
x = torchpulsar.open(search, "jax", halves)[:100]
assert x.sharding == halves and np.array_equal(x, wanted[:100])

file = torchpulsar.open(table, "jax", "cpu:1")
assert file.column("DAT_SCL").devices() == {second}
try:
    file.column("OFFS_SUB")
except TypeError as error:
    assert "jax_enable_x64" in str(error)
else:
    raise AssertionError("there are no float64")
for library in ("numpy", "torch"):
    assert file.column("OFFS_SUB", library=library).shape == (4, 1)

torchpulsar.write(new, torchpulsar.open(search, "jax", "cpu:1")[:], like=wanted)
assert np.array_equal(torchpulsar.open(new, "numpy")[:], wanted[:])
print("done")
"""


def test_devices_of_jax(tmp_path):
    pytest.importorskip("jax")
    (tmp_path / "a.fil").write_bytes(filterbank(numbers((200, 1, 64), 8), 8))
    psrfits(tmp_path / "a.fits", numbers((64, 2, 16), 4), 4, 4)
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu"}
    command = [sys.executable, "-c", JAX, tmp_path / "a.fil", tmp_path / "a.fits", tmp_path / "b.fil"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False, env=env)
    assert done.stdout == "done\n", done.stderr[-2000:]


@pytest.mark.parametrize("device", DEVICES)
def test_devices_of_pytorch(tmp_path, device):
    array = numbers((64, 2, 16), 4)
    _, _, weights = psrfits(tmp_path / "a.fits", array, 4, 4)
    file = torchpulsar.open(tmp_path / "a.fits", device=device)
    for one in (file, pickle.loads(pickle.dumps(file))):
        found = one[3:60, 1], one.crops([[5], [0]], (7,)), one.column("DAT_WTS")
        assert {x.device.type for x in found} == {device}
        for x, wanted in zip(found, (array[3:60, 1], np.stack([array[5:12], array[:7]]), weights), strict=True):
            same(x.cpu(), wanted)
    times = np.arange(4.0)[:, None] * 0.5
    if device == "mps":  # which has no numbers with 64 bits
        with pytest.raises(TypeError, match="or for tensors on the CPU"):
            file.column("OFFS_SUB")
    else:
        same(file.column("OFFS_SUB").cpu(), times)
    same(file.column("OFFS_SUB", device="cpu"), times)
    same(file.column("OFFS_SUB", library="numpy"), times)

    x = file[:].float().requires_grad_()
    torchpulsar.write(tmp_path / "b.fil", x, like=file, bits=32)
    same(torchpulsar.open(tmp_path / "b.fil")[:], array.astype("f4"))


def test_devices_that_are_not_there(tmp_path):
    path = tmp_path / "a.fil"
    path.write_bytes(filterbank(numbers((10, 1, 16), 8), 8))
    with pytest.raises(TypeError, match="PyTorch and arrays of JAX"):
        torchpulsar.open(path, "numpy", "cuda")
    with pytest.raises(RuntimeError):
        torchpulsar.open(path, device="nowhere")
