//! Where the numbers of a file are, and what they mean.

use bolide_base::{DType, Error, Result, Source};

use crate::formats::vdif::Frames;
use crate::formats::{dada, guppi, psrfits, sigproc, vdif};
use crate::header::{Header, Moment, damaged, up_to};

/// A column of the table SUBINT.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    /// The first byte in a row.
    pub at: u64,
    /// So many numbers, or bytes of what is no number.
    pub count: u64,
    /// The letter of its type in FITS.
    pub kind: u8,
    /// Whether its numbers are to be scaled as any column of FITS can be.
    pub is_scaled: bool,
}

impl Column {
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

/// The table SUBINT of PSRFITS.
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
    /// Frames of VDIF, each with a header that says which one it is.
    Frames(Frames),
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
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Sigproc => "sigproc",
            Format::Psrfits => "psrfits",
            Format::Guppi => "guppi",
            Format::Dada => "dada",
            Format::Vdif => "vdif",
        }
    }

    /// By its own name, or one of the endings that its files have.
    pub fn of(name: &str) -> Option<Format> {
        Some(match &*name.to_ascii_lowercase() {
            "sigproc" | "fil" | "tim" => Format::Sigproc,
            "psrfits" | "fits" | "sf" => Format::Psrfits,
            "guppi" | "raw" => Format::Guppi,
            "dada" => Format::Dada,
            "vdif" => Format::Vdif,
            _ => return None,
        })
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
    /// In MHz, or empty if the file does not tell.
    pub frequencies: Vec<f64>,
    /// Seconds from one sample to the next.
    pub step: Option<f64>,
    /// When the first sample began.
    pub start: Option<Moment>,
}

impl Layout {
    pub fn of(file: &dyn Source) -> Result<Layout> {
        let head = up_to(file, 0, 4096)?;
        let mut layout = if head.starts_with(b"SIMPLE  =") {
            psrfits::layout(file)
        } else if head.get(4..).is_some_and(|head| head.starts_with(b"HEADER_START")) {
            sigproc::layout(file)
        } else if dada::is_one(&head) {
            dada::layout(file)
        } else if guppi::is_one(&head) {
            guppi::layout(file)
        } else if vdif::is_one(file, &head)? {
            vdif::layout(file)
        } else {
            return Err(Error::File(
                "this is no file of SIGPROC, PSRFITS, GUPPI, DADA or VDIF that anybody could know by its first bytes"
                    .into(),
            ));
        }?;
        // A small file can claim to have very many channels, and nobody should make memory for them.
        let samples = match &layout.blocks {
            Blocks::Even { samples, .. } => *samples,
            Blocks::Listed(places) => places.iter().map(|place| place.count).max().unwrap_or(0),
            Blocks::Frames(frames) => frames.samples,
        };
        if layout.bytes(samples.max(1)).is_none() || layout.shape.iter().any(|len| *len > 1 << 62) {
            return damaged("it has an impossible shape");
        }
        // No recording is from another time.
        layout.start = layout.start.filter(|start| (1..10_000_000).contains(&start.day));
        Ok(layout)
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

/// The middles of channels that all have the same width.
pub fn even_frequencies(first: f64, step: f64, count: u64, file: &dyn Source) -> Vec<f64> {
    // Of a damaged file, only what is in the file can be large.
    if count > 8 * file.size() { vec![] } else { (0..count).map(|i| first + i as f64 * step).collect() }
}

/// The same from the middle of a band and its width, which is negative if the first channel is the highest one.
pub fn band(header: &Header, middle: &str, width: &str, count: u64, file: &dyn Source) -> Vec<f64> {
    let (Some(middle), Some(width)) = (header.float(middle), header.float(width)) else { return vec![] };
    let step = width / count.max(1) as f64;
    even_frequencies(middle - width / 2.0 + step / 2.0, step, count, file)
}
