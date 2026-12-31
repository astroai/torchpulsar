//! Reads pulsar and radio burst data straight into the memory of tensors: filterbank files of SIGPROC and of Breakthrough
//! Listen, which are HDF5, PSRFITS, and the voltages of GUPPI, DADA, VDIF, Mark 5B and Mark 4. It writes most of them, and
//! adds up the shifted channels that a search for dispersed pulses needs.
//!
//! ```no_run
//! use torchpulsar::file::File;
//! use torchpulsar::layout::Hints;
//! use torchpulsar::read::{Numbers, Span, read};
//!
//! let file = File::at("search.fil", Hints::default());
//! let array = file.with(|open| {
//!     // 4096 samples of all channels.
//!     let [_, polarizations, channels, bins] = open.layout.shape.map(Span::all);
//!     let part = [Span { start: 1000, count: 4096, step: 1 }, polarizations, channels, bins];
//!     let shape = part.map(|span| span.count);
//!     read(open, &[part], &shape[..3], Numbers::Raw)
//! })?;
//! # Ok::<_, bolide_base::Error>(())
//! ```

pub mod file;
pub mod formats;
pub mod frames;
pub mod header;
pub mod layout;
#[cfg(feature = "python")]
pub mod python;
pub mod read;
pub mod recording;
pub mod shifts;
pub mod write;
