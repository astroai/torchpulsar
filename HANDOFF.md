# Handoff: torchpulsar

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads,
what it promises, and how to build and test it.

- **What it is.** Recordings of pulsars and fast radio bursts, in filterbank files of SIGPROC and in PSRFITS, into tensors,
  in Rust. It does not write. It stands on [bolide](https://github.com/astroai/bolide) at `8983c4bd`.
- **State.** Its tests pass on Linux. Numbers equal those of sigpyproc in files from Parkes, and those of Astropy for the
  scales of a PSRFITS file with 4 bits. It is private, and not on PyPI.

`export CARGO_NET_GIT_FETCH_WITH_CLI=true` lets cargo fetch bolide, which is private, with the login of git.

## Open

1. It does not correct for dispersion, join files, or read raw voltages (GUPPI, DADA), HDF5 of Breakthrough Listen, or
   folded files of SIGPROC.
2. Frequencies are those of the first row of PSRFITS.
3. io-harness has no questions about it, and the wheels for the Mac, ARM and Windows have not run anywhere.
4. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
