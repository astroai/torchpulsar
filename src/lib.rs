//! Reads pulsar and radio burst data straight into the memory of tensors: filterbank files of SIGPROC and of Breakthrough
//! Listen, which are HDF5, PSRFITS, and the voltages of GUPPI, DADA and VDIF. It writes all of them but VDIF, and adds
//! up the shifted channels that a search for dispersed pulses needs.
//!
//! ```no_run
//! use torchpulsar::file::File;
//! use torchpulsar::read::{Axis, Numbers, read};
//!
//! let file = File::at("search.fil");
//! let array = file.with(|open| {
//!     // 4096 samples of all channels.
//!     let all = |len: u64| Axis { start: 0, count: len as usize, step: 1 };
//!     let [_, polarizations, channels, bins] = open.layout.shape.map(all);
//!     let part = [Axis { start: 1000, count: 4096, step: 1 }, polarizations, channels, bins];
//!     let shape = part.map(|axis| axis.count);
//!     read(open, &[part], &shape[..3], Numbers::Raw)
//! })?;
//! # Ok::<_, bolide_base::Error>(())
//! ```

pub mod file;
pub mod formats;
pub mod header;
pub mod layout;
#[cfg(feature = "python")]
pub mod python;
pub mod read;
pub mod recording;
pub mod shifts;
pub mod write;
