//! Where the numbers of a file are, and what they mean.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::{DType, Error, Result, Source};

use crate::formats::{dada, guppi, mark4, mark5b, prepfold, presto, psrfits, sigproc, vdif};
use crate::frames::Frames;
use crate::header::{Header, Moment, damaged};

/// A column of the table SUBINT, or of what a file of PRESTO says about its profiles.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    /// The first byte in a row.
    pub at: u64,
    /// So many numbers, or bytes of what is no number.
    pub count: u64,
    /// So many bytes are from one number to the next, if there are others between them.
    pub apart: Option<u64>,
    /// The letter of its type in FITS.
    pub kind: u8,
    /// Whether its numbers are to be scaled as any column of FITS can be.
    pub is_scaled: bool,
}

impl Column {
    /// The numbers it has, if they are plain ones.
    pub fn numbers(&self) -> Option<DType> {
        self.dtype().filter(|_| !self.is_scaled)
    }

    pub fn dtype(&self) -> Option<DType> {
        Some(match self.kind {
            b'B' => DType::UInt8,
            b'I' => DType::Int16,
            b'J' => DType::Int32,
            b'K' => DType::Int64,
            b'E' => DType::Float32,
            b'D' => DType::Float64,
            _ => return None,
        })
    }
}

/// The table SUBINT of PSRFITS, or one that a file of PRESTO has in its place.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// Its first byte.
    pub at: u64,
    pub columns: Vec<Column>,
    pub rows: u64,
    /// The bytes of a row.
    pub row: u64,
}

/// How to make numbers of the ones in PSRFITS: `((number - zero) * scale + offset) * weight`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scales {
    pub zero: f32,
    /// Columns with a number for each channel of each polarization, and with one for each channel.
    pub scale: Option<Column>,
    pub offset: Option<Column>,
    pub weight: Option<Column>,
}

/// What the numbers of a file stand for.
#[derive(Clone, Debug, PartialEq)]
pub enum Levels {
    /// Themselves.
    Same,
    Scales(Scales),
    /// One voltage for each number that so few bits can be.
    Table(Vec<f32>),
}

/// Samples that follow each other in a file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// The first of them, and how many there are.
    pub start: u64,
    pub count: u64,
    /// The byte where the numbers of the block begin.
    pub at: u64,
}

/// Where the samples of a file are.
#[derive(Clone, Debug, PartialEq)]
pub enum Blocks {
    /// So many blocks, always as many bytes apart, with as many samples each. The last one can have more. SIGPROC has a
    /// single block.
    Even { at: u64, apart: u64, samples: u64, count: u64 },
    /// Blocks in the order of their samples. What would be between two of them was lost.
    Listed(Vec<Place>),
    /// Frames of VDIF, Mark 5B or Mark 4, each with a header that says which one it is.
    Frames(Frames),
    /// The chunks of a dataset in HDF5, with so many samples each. Only torchhdf5 knows where they are.
    Chunks { samples: u64 },
}

/// The middles of the channels in MHz. Some files have hundreds of millions of them.
#[derive(Clone, Debug, PartialEq)]
pub enum Frequencies {
    /// The file does not tell.
    Unknown,
    /// So many, each as far from the one before it.
    Even {
        first: f64,
        step: f64,
        count: u64,
    },
    Listed(Vec<f64>),
}

impl Frequencies {
    /// Channels that all have the same width.
    pub fn even(first: f64, step: f64, count: u64, file: &dyn Source) -> Frequencies {
        // Nobody should make memory for the channels that a damaged file claims to have.
        if count == 0 || count > 8 * file.size() { Frequencies::Unknown } else { Self::Even { first, step, count } }
    }

    /// The same from the middle of a band and its width, which is negative if the first channel is the highest one.
    pub fn band(header: &Header, middle: &str, width: &str, count: u64, file: &dyn Source) -> Frequencies {
        let (Some(middle), Some(width)) = (header.float(middle), header.float(width)) else {
            return Frequencies::Unknown;
        };
        let step = width / count.max(1) as f64;
        Frequencies::even(middle - width / 2.0 + step / 2.0, step, count, file)
    }

    pub fn listed(all: Vec<f64>) -> Frequencies {
        if all.is_empty() { Frequencies::Unknown } else { Frequencies::Listed(all) }
    }

    /// None if the file does not tell.
    pub fn count(&self) -> Option<u64> {
        match self {
            Frequencies::Unknown => None,
            Frequencies::Even { count, .. } => Some(*count),
            Frequencies::Listed(all) => Some(all.len() as u64),
        }
    }

    /// One of them, which has to be there.
    pub fn get(&self, channel: u64) -> f64 {
        match self {
            Frequencies::Unknown => f64::NAN,
            Frequencies::Even { first, step, .. } => first + channel as f64 * step,
            Frequencies::Listed(all) => all[channel as usize],
        }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = f64> {
        (0..self.count().unwrap_or(0) as usize).map(|channel| self.get(channel as u64))
    }

    pub fn are_finite(&self) -> bool {
        match self {
            Frequencies::Unknown => true,
            Frequencies::Even { first, count, .. } => first.is_finite() && self.get(*count).is_finite(),
            Frequencies::Listed(all) => all.iter().all(|number| number.is_finite()),
        }
    }

    /// The channels whose middles are not lower than one frequency and not higher than another one. An error if there
    /// are others between them.
    pub fn within(&self, low: f64, high: f64) -> Result<Range<u64>> {
        let Some(count) = self.count() else {
            return Err(Error::Argument("the file does not say which frequencies its channels have".into()));
        };
        let is_in = |channel: u64| (low..=high).contains(&self.get(channel));
        if let Frequencies::Even { first, step, .. } = self
            && *step != 0.0
        {
            // These are not exact, so look at one more on each side.
            let ends = [low, high].map(|end| (end - first) / step);
            let from = (ends[0].min(ends[1]).ceil() - 1.0).clamp(0.0, count as f64) as u64;
            let end = (ends[0].max(ends[1]).floor() + 2.0).clamp(0.0, count as f64) as u64;
            let mut all = from..end.max(from);
            while !all.is_empty() && !is_in(all.start) {
                all.start += 1;
            }
            while !all.is_empty() && !is_in(all.end - 1) {
                all.end -= 1;
            }
            return Ok(all);
        }
        let Some(first) = (0..count).find(|channel| is_in(*channel)) else { return Ok(0..0) };
        let end = (first..count).rev().find(|channel| is_in(*channel)).map_or(first, |last| last + 1);
        if (first..end).all(is_in) {
            return Ok(first..end);
        }
        Err(Error::Argument("the channels with these frequencies are not next to each other".into()))
    }

    /// Whether these are the same ones, but for a hundredth of a channel.
    pub fn are_close(&self, others: &Frequencies) -> bool {
        let count = self.count();
        let width = count.filter(|count| *count > 1).map_or(0.0, |_| (self.get(1) - self.get(0)).abs());
        let is_close = |channel: u64| {
            let (one, other) = (self.get(channel), others.get(channel));
            (one - other).abs() <= 0.01 * width.max(1e-6 * one.abs())
        };
        count == others.count()
            && match (self, others, count) {
                (_, _, None) => true,
                (Frequencies::Even { .. }, Frequencies::Even { .. }, Some(count)) => is_close(0) && is_close(count - 1),
                (_, _, Some(count)) => (0..count).all(is_close),
            }
    }
}

/// What the last axis has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Last {
    /// A single number, so there is no such axis.
    Nothing,
    /// The bins of a pulse.
    Bins,
    /// The real and the imaginary part of a voltage.
    Parts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Sigproc,
    Psrfits,
    Guppi,
    Dada,
    Vdif,
    Mark5b,
    Mark4,
    Hdf5,
    Presto,
    Prepfold,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Sigproc => "sigproc",
            Format::Psrfits => "psrfits",
            Format::Guppi => "guppi",
            Format::Dada => "dada",
            Format::Vdif => "vdif",
            Format::Mark5b => "mark5b",
            Format::Mark4 => "mark4",
            Format::Hdf5 => "hdf5",
            Format::Presto => "presto",
            Format::Prepfold => "prepfold",
        }
    }

    /// By its own name, or one of the endings that its files have.
    pub fn of(name: &str) -> Option<Format> {
        Some(match &*name.to_ascii_lowercase() {
            "sigproc" | "fil" | "tim" => Format::Sigproc,
            "psrfits" | "fits" | "sf" | "rf" | "cf" | "ar" => Format::Psrfits,
            "guppi" | "raw" => Format::Guppi,
            "dada" => Format::Dada,
            "vdif" => Format::Vdif,
            "mark5b" | "m5b" => Format::Mark5b,
            "mark4" | "m4" => Format::Mark4,
            "hdf5" | "h5" => Format::Hdf5,
            "presto" | "dat" => Format::Presto,
            "prepfold" | "pfd" => Format::Prepfold,
            _ => return None,
        })
    }
}

/// What somebody knows about a file. Some formats do not say everything in their headers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hints {
    pub channels: Option<u64>,
    pub bits: Option<u64>,
    /// Seconds from one sample to the next.
    pub step: Option<f64>,
    /// A modified Julian date that is not far from the recording.
    pub day: Option<f64>,
    /// The file is a time series of PRESTO, and this is from the other file, which has its header.
    pub series: Option<Arc<presto::Series>>,
}

impl Hints {
    /// An error if the file says something else.
    pub fn check(&self, layout: &Layout) -> Result<()> {
        let wrong = |name: &str, given: String, found: String| {
            Err(Error::Argument(format!("the file has {name}={found}, and not {given}")))
        };
        for (name, given, found) in [("channels", self.channels, layout.shape[2]), ("bits", self.bits, layout.bits)] {
            if let Some(given) = given.filter(|given| *given != found) {
                return wrong(name, given.to_string(), found.to_string());
            }
        }
        match (self.step, layout.step) {
            (Some(given), Some(found)) if (given - found).abs() <= 1e-6 * found => Ok(()),
            (Some(given), Some(found)) => wrong("step", given.to_string(), found.to_string()),
            (Some(_), None) => Err(Error::Argument("this file has no samples of the same length".into())),
            (None, _) => Ok(()),
        }
    }
}

/// A file has blocks of samples, each of which has all polarizations, channels, and bins or parts.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub format: Format,
    /// For PSRFITS those of the file and of SUBINT, and otherwise a single one.
    pub headers: Vec<Header>,
    /// Samples or subintegrations, polarizations, channels, and bins or parts.
    pub shape: [u64; 4],
    pub last: Last,
    /// The bits of a number.
    pub bits: u64,
    /// What the numbers are in memory.
    pub dtype: DType,
    /// Whether the numbers begin with the highest byte, or in a byte with the highest bits.
    pub is_big: bool,
    pub blocks: Blocks,
    /// So many numbers lie between two neighbours on each axis, within a block.
    pub strides: [u64; 4],
    /// So many samples at the end may come again at the beginning of the next file.
    pub overlap: u64,
    pub table: Option<Table>,
    pub levels: Levels,
    pub frequencies: Frequencies,
    /// Seconds from one sample to the next.
    pub step: Option<f64>,
    /// When the first sample began.
    pub start: Option<Moment>,
}

impl Layout {
    /// Of a file that is not HDF5. [`Open`](crate::read::Open) knows those too.
    pub fn of(file: &dyn Source, head: &[u8], hints: &Hints) -> Result<Layout> {
        let layout = if let Some(series) = &hints.series {
            presto::layout(file, series)
        } else if head.starts_with(b"SIMPLE  =") {
            psrfits::layout(file)
        } else if head.get(4..).is_some_and(|head| head.starts_with(b"HEADER_START")) {
            sigproc::layout(file)
        } else if dada::is_one(head) {
            dada::layout(file)
        } else if guppi::is_one(head) {
            guppi::layout(file)
        } else if let Some(layout) = prepfold::find(file, head)? {
            Ok(layout)
        } else if vdif::is_one(file, head)? {
            vdif::layout(file, hints)
        } else if let Some(at) = mark5b::find(file)? {
            mark5b::layout(file, at, hints)
        } else if let Some((at, tracks)) = mark4::find(file)? {
            mark4::layout(file, at, tracks, hints)
        } else {
            return Err(Error::File(
                "this is no file of SIGPROC, PSRFITS, GUPPI, DADA, VDIF, Mark 5B, Mark 4, HDF5 or PRESTO that anybody \
                 could know by its first bytes. A .pfd has to be complete, and a .dat has its .inf beside it"
                    .into(),
            ));
        }?;
        layout.checked()
    }

    /// The same layout, if a file can have it.
    pub fn checked(mut self) -> Result<Layout> {
        // A small file can claim to have very many channels, and nobody should make memory for them.
        let samples = match &self.blocks {
            Blocks::Chunks { samples } | Blocks::Even { samples, .. } => *samples,
            Blocks::Listed(places) => places.iter().map(|place| place.count).max().unwrap_or(0),
            Blocks::Frames(frames) => frames.samples,
        };
        if self.bytes(samples.max(1)).is_none() || self.shape.iter().any(|len| *len > 1 << 62) {
            return damaged("it has an impossible shape");
        }
        // No recording is from another time.
        self.start = self.start.filter(|start| (1..10_000_000).contains(&start.day));
        Ok(self)
    }

    /// The bytes of so many samples, if that is a number.
    pub fn bytes(&self, samples: u64) -> Option<u64> {
        let count = self.shape[1..].iter().try_fold(samples, |all, len| all.checked_mul(*len))?;
        count.checked_mul(self.bits).map(|bits| bits.div_ceil(8))
    }

    /// Whether another file has the same kind of numbers, so that both can be parts of one recording.
    pub fn is_like(&self, other: &Layout) -> bool {
        let kind = |layout: &Layout| (layout.dtype, layout.bits, layout.last, layout.shape[1..].to_vec());
        kind(self) == kind(other)
    }
}
