//! Writes recordings, some samples after the other. A file has its name only when it is complete.

use std::fs;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::publish::Draft;
use bolide_base::{DType, Error, Result, pool};
use bolide_gather::{Block, Encoding, scatter, swap};

use crate::formats::{dada, guppi, hdf5, presto, psrfits, sigproc, vdif};
use crate::header::{Moment, Value, unsupported};
use crate::layout::{Format, Frequencies};

/// A thread makes about so many bytes at a time, and so many are in memory at once.
const PART: u64 = 1 << 20;
const AT_ONCE: u64 = 1 << 27;
/// The numbers of a tile take so many bytes.
const TILE: u64 = 1 << 15;

/// What a new file is to have.
#[derive(Clone, Debug)]
pub struct New {
    pub format: Format,
    pub polarizations: u64,
    pub channels: u64,
    /// Two for the real and the imaginary part of a voltage, and otherwise one.
    pub parts: u64,
    /// The bins of folded pulses, and otherwise one. Only PSRFITS has them, and a sample is a subintegration there.
    pub bins: Option<u64>,
    pub dtype: DType,
    pub bits: u64,
    /// Seconds from one sample to the next.
    pub step: f64,
    pub start: Option<Moment>,
    pub frequencies: Frequencies,
    /// Whether the header is of another PSRFITS file with the same channels.
    pub has_band: bool,
    /// More values for the header, and for PSRFITS also for that of the table SUBINT. Those that say how the numbers
    /// lie come from the numbers.
    pub headers: [Vec<(String, Value)>; 2],
    /// The seconds of a turn, for folded pulses, and whether each row has them. Older files do not say it.
    pub period: Option<f64>,
    pub has_period: bool,
    /// More columns of PSRFITS than each file has: their names, how many numbers a row has, and their type.
    pub columns: Vec<(String, u64, DType)>,
    /// Whole tables of another file, for PSRFITS.
    pub tables: Arc<Vec<u8>>,
    /// So many samples are in a block, in a row of PSRFITS, or in a chunk of HDF5. The others have no blocks.
    pub block: u64,
}

impl New {
    /// The numbers of a sample.
    pub fn sample(&self) -> u64 {
        self.polarizations * self.channels * self.parts * self.bins.unwrap_or(1)
    }

    /// The bytes that so many samples take in the file.
    pub fn bytes(&self, samples: u64) -> u64 {
        samples * self.sample() * self.bits / 8
    }

    /// The first channel and the distance to the next one, if they all have the same.
    pub fn band(&self) -> Result<Option<(f64, f64)>> {
        let all = match &self.frequencies {
            Frequencies::Unknown => return Ok(None),
            Frequencies::Even { first, step, .. } => return Ok(Some((*first, *step))),
            Frequencies::Listed(all) => all,
        };
        let (first, steps) = (all[0], all.len() as f64 - 1.0);
        let step = if steps > 0.0 { (all[all.len() - 1] - first) / steps } else { 0.0 };
        let is_even = |(i, frequency): (usize, &f64)| (first + i as f64 * step - frequency).abs() <= 0.01 * step.abs();
        if all.iter().enumerate().all(is_even) {
            return Ok(Some((first, step)));
        }
        unsupported("this format has only channels that are all as far from each other")
    }

    /// The middle of the band and its width, which is negative if the first channel is the highest.
    pub fn middle(&self) -> Result<Option<(f64, f64)>> {
        let steps = self.channels as f64 - 1.0;
        Ok(self.band()?.map(|(first, step)| (first + step * steps / 2.0, step * self.channels as f64)))
    }

    /// Whether files of this format can have such numbers.
    pub fn has(&self) -> bool {
        match (self.format, self.dtype, self.bits) {
            (Format::Sigproc | Format::Vdif, DType::UInt8, 1 | 2 | 4 | 8)
            | (Format::Sigproc, DType::Int8, 8)
            | (Format::Sigproc, DType::UInt16 | DType::Int16, 16)
            | (Format::Psrfits, DType::UInt8, 1 | 2 | 4 | 8)
            | (Format::Psrfits, DType::Int8, 8)
            | (Format::Psrfits | Format::Dada, DType::Int16, 16)
            | (Format::Dada, DType::Int8, 8) => true,
            (Format::Guppi, DType::UInt8, 2) | (Format::Guppi, DType::Int8, 4 | 8) => self.parts == 2,
            (Format::Guppi, DType::Int16, 16) => self.parts == 2,
            (Format::Sigproc | Format::Psrfits | Format::Dada | Format::Hdf5, DType::Float32, 32)
            | (Format::Presto, DType::Float32, 32) => true,
            (Format::Hdf5, DType::UInt8 | DType::Int8, 8) | (Format::Hdf5, DType::UInt16 | DType::Int16, 16) => true,
            _ => false,
        }
    }

    fn check(&self) -> Result<()> {
        let wrong = |what: String| Err(Error::Argument(what));
        if !self.has() {
            let hint = if self.dtype == DType::Float32 { ". ops.quantize makes whole numbers of floats" } else { "" };
            let name = self.dtype.name();
            return unsupported(format!(
                "{} has no numbers of the type {name} with {} bits{hint}",
                self.format.name(),
                self.bits
            ));
        }
        if self.parts == 2 && matches!(self.format, Format::Sigproc | Format::Psrfits | Format::Hdf5) {
            return unsupported(format!(
                "{} is for intensities, and not for voltages with two parts",
                self.format.name()
            ));
        }
        if self.bins.is_some() {
            if !matches!(self.dtype, DType::Int16 | DType::Float32) || self.bits != self.dtype.size() as u64 * 8 {
                return unsupported("folded pulses are int16 or float32. ops.quantize makes whole numbers of floats");
            }
            if self.period.is_some_and(|period| !(period > 0.0 && period.is_finite())) || self.block != 1 {
                return wrong("folded pulses need a period of more than 0 seconds, and have no blocks".into());
            }
        }
        let last = self.bins.unwrap_or(1).checked_mul(self.parts * 64);
        let sample = self.polarizations.checked_mul(self.channels).and_then(|count| count.checked_mul(last?));
        if sample.is_none_or(|bits| bits == 0 || bits > 1 << 40) {
            return wrong("there are no channels, or too many".into());
        }
        if self.format != Format::Vdif && !(self.sample() * self.bits).is_multiple_of(8) {
            return unsupported("a sample has to end with a whole byte");
        }
        // A time series of PRESTO has those that were added up.
        let count = self.frequencies.count().filter(|_| self.format != Format::Presto);
        if let Some(count) = count.filter(|count| *count != self.channels) {
            return wrong(format!("there are {count} frequencies for {} channels", self.channels));
        }
        if !self.frequencies.are_finite() || !(self.step > 0.0 && self.step.is_finite()) {
            return wrong("the frequencies have to be numbers, and the step more than 0".into());
        }
        if self.block == 0 || self.bytes(1).checked_mul(self.block).is_none_or(|bytes| bytes > 1 << 40) {
            return wrong(format!("a block cannot have {} samples", self.block));
        }
        match self.format {
            Format::Vdif => vdif::check(self),
            Format::Presto => presto::check(self),
            _ => Ok(()),
        }
    }

    /// How many samples are best in a block, if somebody writes so many at once. All blocks are complete then, unless
    /// only blocks that are much too small would be.
    pub fn best_block(&self, samples: u64) -> u64 {
        if self.format == Format::Hdf5 {
            return hdf5::best_block(self);
        }
        if self.format == Format::Vdif {
            return vdif::best_block(self, samples);
        }
        // Programs read and write one of them at a time.
        let (bytes, most) = if self.format == Format::Guppi { (1 << 25, u64::MAX) } else { (1 << 22, 8192) };
        let most = (bytes / self.bytes(1).max(1)).clamp(1, most);
        let least = samples.div_ceil(most).max(1);
        match (least..=least * 16).find(|blocks| samples.is_multiple_of(*blocks)) {
            Some(blocks) => (samples / blocks).max(1),
            // Raw files need complete ones.
            None if self.format == Format::Guppi => samples,
            None => most,
        }
    }

    fn has_blocks(&self) -> bool {
        matches!(self.format, Format::Psrfits | Format::Guppi | Format::Vdif)
    }

    /// What is in front of the first block, for so many samples in all.
    fn header(&self, samples: u64) -> Result<Vec<u8>> {
        match self.format {
            Format::Sigproc => sigproc::header_for(self),
            Format::Psrfits => psrfits::header_for(self, samples),
            // Each of their blocks has one of its own.
            Format::Guppi | Format::Vdif => Ok(vec![]),
            Format::Dada => dada::header_for(self, samples),
            Format::Mark5b | Format::Mark4 => unsupported(format!("nothing here writes {}", self.format.name())),
            // It is in a file of its own.
            Format::Presto => Ok(vec![]),
            Format::Hdf5 => unreachable!("torchhdf5 writes these"),
        }
    }

    /// Some samples as the file has them. `numbers` has all axes as tensors have them.
    fn encode(&self, numbers: &[u8], samples: u64, out: &mut Vec<u8>) -> Result<()> {
        let size = self.dtype.size();
        let is_big = self.format == Format::Psrfits;
        let swapped = (size > 1 && is_big != cfg!(target_endian = "big")).then_some(size);
        let [polarizations, channels, parts] = [self.polarizations, self.channels, self.parts];
        // So many numbers are between two neighbours on each axis in the file, if that is not as in tensors.
        let strides = match self.format {
            Format::Sigproc | Format::Psrfits | Format::Mark5b | Format::Mark4 | Format::Hdf5 | Format::Presto => None,
            Format::Dada => Some([self.sample(), parts, polarizations * parts]),
            Format::Guppi => Some([polarizations * parts, parts, polarizations * parts * samples]),
            Format::Vdif => Some([channels * parts, channels * parts * samples, parts]),
        };
        let first = out.len();
        let mut turned = vec![];
        let mut numbers = numbers;
        if let Some([time, polarization, channel]) = strides {
            let to = if self.bits < 8 { &mut turned } else { &mut *out };
            let start = to.len();
            to.resize(start + numbers.len(), 0);
            // Neighbours on one side are far from each other on the other one, so this goes on in tiles that a cache
            // has room for.
            let tile = (TILE / (self.sample() * size as u64)).max(16);
            for sample in (0..samples).step_by(tile as usize) {
                let mut block = Block::run(0, sample * self.sample(), (sample * time) as usize, 1);
                block.repeat(parts as usize, 1, 1);
                block.repeat(tile.min(samples - sample) as usize, self.sample(), time as usize);
                block.repeat(polarizations as usize, channels * parts, polarization as usize);
                block.repeat(channels as usize, parts, channel as usize);
                scatter(numbers, 0, &block, Encoding::Plain { size, swapped: None }, &mut to[start..])?;
            }
            numbers = &turned;
        } else if self.bits >= 8 {
            out.extend_from_slice(numbers);
        }
        if self.bits < 8 {
            let is_big = match self.format {
                Format::Sigproc | Format::Vdif => false,
                Format::Guppi => self.bits == 4,
                _ => true,
            };
            return pack(numbers, self.bits, self.dtype == DType::Int8, is_big, out);
        }
        swap(&mut out[first..], swapped);
        Ok(())
    }
}

/// Put several numbers with few bits into each byte. `numbers` has a byte for each.
fn pack(numbers: &[u8], bits: u64, is_signed: bool, is_big: bool, out: &mut Vec<u8>) -> Result<()> {
    let highest = (1u8 << bits) - 1;
    // Half of them are for numbers below 0.
    let shift = if is_signed { 1 << (bits - 1) } else { 0 };
    if numbers.iter().fold(0, |all, number| all | number.wrapping_add(shift)) > highest {
        return Err(Error::Argument(format!("a number does not fit into {bits} bits")));
    }
    match (bits, is_big) {
        (1, true) => put::<8>(numbers, [7, 6, 5, 4, 3, 2, 1, 0], highest, out),
        (1, false) => put::<8>(numbers, [0, 1, 2, 3, 4, 5, 6, 7], highest, out),
        (2, true) => put::<4>(numbers, [6, 4, 2, 0], highest, out),
        (2, false) => put::<4>(numbers, [0, 2, 4, 6], highest, out),
        (_, true) => put::<2>(numbers, [4, 0], highest, out),
        (_, false) => put::<2>(numbers, [0, 4], highest, out),
    }
    Ok(())
}

/// `places` says where the bits of each of `N` numbers go in their byte.
fn put<const N: usize>(numbers: &[u8], places: [u8; N], highest: u8, out: &mut Vec<u8>) {
    out.extend(numbers.as_chunks::<N>().0.iter().map(|numbers| {
        let mut byte = 0;
        for (number, place) in numbers.iter().zip(places) {
            byte |= (number & highest) << place;
        }
        byte
    }));
}

/// Numbers of a column that PSRFITS has beside those of the samples, for one row or for several.
#[derive(Clone, Debug, PartialEq)]
pub struct Beside {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// As they are in memory.
    pub bytes: Vec<u8>,
}

/// The same as the file has them.
#[derive(Clone, Debug, PartialEq)]
pub struct Cells {
    pub name: String,
    /// The bytes of a row.
    pub size: usize,
    /// Of one row, which is for all of them, or of each.
    pub bytes: Vec<u8>,
}

impl Cells {
    pub fn row(&self, row: usize) -> &[u8] {
        let is_same = self.bytes.len() == self.size;
        &self.bytes[if is_same { 0 } else { row * self.size }..][..self.size]
    }
}

/// Where the numbers go.
enum Sink {
    Plain {
        draft: Draft,
        file: fs::File,
        /// For PRESTO, the file with the header.
        other: Option<(Draft, fs::File)>,
    },
    Hdf5(torchhdf5::Writer),
}

/// A file that is being written. If it is dropped before [`Writer::finish`], there is no file.
pub struct Writer {
    path: PathBuf,
    sink: Sink,
    new: New,
    samples: u64,
    blocks: u64,
    /// The samples of a block that is not complete yet.
    pending: Vec<u8>,
    /// What its row has beside them.
    beside: Vec<Cells>,
}

impl Writer {
    pub fn create(path: &Path, new: New, replaces: bool) -> Result<Writer> {
        new.check()?;
        let failed = |error: io::Error| Error::io(path, &error);
        let sink = if new.format == Format::Hdf5 {
            Sink::Hdf5(torchhdf5::Writer::create(path, replaces, None)?)
        } else {
            let header = new.header(0)?;
            let (draft, mut file) = Draft::new(path, replaces, ".torchpulsar").map_err(failed)?;
            file.write_all(&header).map_err(failed)?;
            let other = (new.format == Format::Presto).then(|| path.with_extension("inf"));
            let other =
                other.map(|path| Draft::new(&path, replaces, ".torchpulsar").map_err(|error| Error::io(&path, &error)));
            Sink::Plain { draft, file, other: other.transpose()? }
        };
        Ok(Writer { path: path.into(), sink, new, samples: 0, blocks: 0, pending: vec![], beside: vec![] })
    }

    /// Whether numbers of this type and shape can follow the ones that are there.
    pub fn check(&self, shape: &[usize], dtype: DType) -> Result<()> {
        let New { polarizations, channels, parts, bins, .. } = self.new;
        let mut axes = vec![polarizations, channels];
        axes.extend(bins);
        let is_complex = dtype == DType::Complex64;
        if parts == 2 && !is_complex {
            axes.push(2);
        }
        let is_same = shape.get(1..).is_some_and(|shape| shape.iter().map(|len| *len as u64).eq(axes));
        let is_type = if is_complex { parts == 2 && self.new.dtype == DType::Float32 } else { dtype == self.new.dtype };
        if is_same && is_type {
            return Ok(());
        }
        Err(Error::Argument("all samples of a file have the same type, polarizations, channels and bins".into()))
    }

    /// The columns that belong to the next so many samples of PSRFITS, as the file has them: with one row for all of
    /// them, or one for each.
    pub fn beside(&self, samples: u64, given: Vec<Beside>) -> Result<Vec<Cells>> {
        if !given.is_empty() && self.new.format != Format::Psrfits {
            return Err(Error::Argument("only PSRFITS has scales, offsets and weights, or other columns".into()));
        }
        let rows = samples.div_ceil(self.new.block) as usize;
        let cells = given.into_iter().map(|one| psrfits::cells(&self.new, one, rows)).collect::<Result<Vec<_>>>()?;
        if self.new.columns.iter().any(|(name, ..)| !cells.iter().any(|cells| cells.name == *name)) {
            return Err(Error::Argument("each part of the file needs the same columns".into()));
        }
        if !self.pending.is_empty() && cells != self.beside {
            return Err(Error::Argument(format!(
                "a row of PSRFITS has {} samples, and all of them the same scales. Write as many at a time",
                self.new.block
            )));
        }
        Ok(cells)
    }

    /// Write more samples: all numbers of the first one, with its polarizations, channels and parts, and so on.
    /// [`Writer::beside`] has made `beside`.
    pub fn append(&mut self, numbers: &[u8], beside: Vec<Cells>) -> Result<()> {
        let sample = self.new.sample() as usize * self.new.dtype.size();
        if !numbers.len().is_multiple_of(sample) {
            return Err(Error::Argument("the last sample is not complete".into()));
        }
        self.samples += (numbers.len() / sample) as u64;
        let is_same = self.new.bits >= 8 && (self.new.dtype.size() == 1 || cfg!(target_endian = "little"));
        match &mut self.sink {
            Sink::Hdf5(_) if numbers.is_empty() => return Ok(()),
            Sink::Hdf5(file) => return hdf5::append(file, &self.new, numbers),
            Sink::Plain { file, .. } if matches!(self.new.format, Format::Sigproc | Format::Presto) && is_same => {
                return file.write_all(numbers).map_err(|error| Error::io(&self.path, &error));
            }
            Sink::Plain { .. } => (),
        }
        let block = if self.new.has_blocks() { self.new.block } else { (PART / sample as u64).max(1) };
        let block = usize::try_from(block).unwrap_or(usize::MAX).saturating_mul(sample);
        let mut numbers = numbers;
        if !self.pending.is_empty() {
            let missing;
            (missing, numbers) = numbers.split_at((block - self.pending.len()).min(numbers.len()));
            self.pending.extend_from_slice(missing);
            if self.pending.len() < block {
                return Ok(());
            }
            let pending = std::mem::take(&mut self.pending);
            self.blocks(&[&pending], &beside, 0)?;
        }
        let (whole, rest) = numbers.split_at(numbers.len() / block * block);
        let blocks: Vec<&[u8]> = whole.chunks_exact(block).collect();
        let together = (AT_ONCE as usize / block).max(1);
        // If something was pending, these have only one row.
        for (i, some) in blocks.chunks(together).enumerate() {
            self.blocks(some, &beside, i * together)?;
        }
        if self.new.has_blocks() && !rest.is_empty() {
            self.pending.extend_from_slice(rest);
            let of = |cells: Cells| Cells { bytes: cells.row(blocks.len()).to_vec(), ..cells };
            self.beside = beside.into_iter().map(of).collect();
        } else if !rest.is_empty() {
            self.blocks(&[rest], &[], 0)?;
        }
        Ok(())
    }

    /// `beside` has the first of these blocks at `row`.
    fn blocks(&mut self, blocks: &[&[u8]], beside: &[Cells], row: usize) -> Result<()> {
        let sample = self.new.sample() * self.new.dtype.size() as u64;
        let (new, first) = (&self.new, self.blocks);
        let parts = blocks.iter().enumerate().collect();
        let made = pool::map_each(parts, pool::available(), |(i, numbers): (usize, &&[u8])| {
            let samples = numbers.len() as u64 / sample;
            let mut out = Vec::with_capacity(new.bytes(samples) as usize + 4096);
            match new.format {
                Format::Psrfits => psrfits::row_for(new, beside, row + i, first + i as u64, &mut out),
                Format::Guppi => out = guppi::header_for(new, first + i as u64)?,
                Format::Vdif => {
                    let mut encoded = vec![];
                    new.encode(numbers, samples, &mut encoded)?;
                    vdif::frames_for(new, first + i as u64, &encoded, &mut out)?;
                    return Ok(out);
                }
                _ => (),
            }
            new.encode(numbers, samples, &mut out)?;
            Ok::<_, Error>(out)
        })?;
        let Sink::Plain { file, .. } = &mut self.sink else { unreachable!("torchhdf5 has blocks of its own") };
        for bytes in made {
            file.write_all(&bytes).map_err(|error| Error::io(&self.path, &error))?;
        }
        self.blocks += blocks.len() as u64;
        Ok(())
    }

    /// Complete the file and give it its name. Until then, nobody sees it.
    pub fn finish(mut self) -> Result<()> {
        if self.samples == 0 {
            return Err(Error::Argument("there are no samples to write".into()));
        }
        if !self.pending.is_empty() {
            let sample = self.new.sample() as usize * self.new.dtype.size();
            if matches!(self.new.format, Format::Guppi | Format::Vdif) {
                return Err(Error::Argument(format!(
                    "the last block has only {} of {} samples, and such a file has no way to say so",
                    self.pending.len() / sample,
                    self.new.block
                )));
            }
            // The header says how many samples there are, so nobody takes these for some.
            let mut pending = std::mem::take(&mut self.pending);
            pending.resize(sample * self.new.block as usize, 0);
            let beside = std::mem::take(&mut self.beside);
            self.blocks(&[&pending], &beside, 0)?;
        }
        let (draft, mut file, other) = match self.sink {
            Sink::Hdf5(file) => return hdf5::finish(file, &self.new),
            Sink::Plain { draft, file, other } => (draft, file, other),
        };
        if let Some((draft, mut file)) = other {
            let lines = presto::header_for(&self.new, &self.path, self.samples)?;
            let done = file.write_all(&lines).and_then(|()| draft.publish(file, false));
            done.map_err(|error| Error::io(&self.path.with_extension("inf"), &error))?;
        }
        let header = self.new.header(self.samples)?;
        let mut end = vec![];
        if self.new.format == Format::Psrfits {
            let size = header.len() as u64 + self.blocks * psrfits::row_bytes(&self.new);
            end.resize((size.next_multiple_of(psrfits::BLOCK) - size) as usize, 0);
        }
        let mut complete = || {
            file.write_all(&end)?;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&header)
        };
        let done = complete().and_then(|()| draft.publish(file, false));
        done.map_err(|error| Error::io(&self.path, &error))
    }
}
