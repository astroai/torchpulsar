//! Voltages in VDIF, the format of interferometers over the whole earth. A file has small frames, each with a header
//! that says which moment and which thread it is from. Some of them can be missing, or not where they should be.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use bolide_base::{DType, Result, Source, pool};
use bolide_gather::{Origin, each_part};

use crate::header::{Header, Moment, Value, damaged, day_of, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels};

/// The words of a header that every frame has.
const WORDS: usize = 8;
const LONGEST: u64 = WORDS as u64 * 4;
/// A frame can be so many frames of all threads away from its place.
const SLACK: u64 = 64;
/// A thread reads about so many bytes at a time to look for frames.
const PART: u64 = 1 << 21;
/// No recording has so many.
const MOST_THREADS: u64 = 1 << 10;

/// The levels for 1, 2, 4 and 8 bits, as other programs for this format have them too. The same noise gives voltages of
/// about the same size with any number of bits.
fn levels(bits: u64) -> Vec<f32> {
    match bits {
        1 => vec![-1.0, 1.0],
        2 => vec![-3.316_505, -1.0, 1.0, 3.316_505],
        4 => (0..16).map(|code| (code as f32 - 8.0) / 2.95).collect(),
        _ => (0..256).map(|code| (code as f32 - 127.5) / 35.5).collect(),
    }
}

/// The header of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame([u32; WORDS]);

impl Frame {
    fn of(bytes: &[u8]) -> Option<Frame> {
        let mut words = [0; WORDS];
        let (found, _) = bytes.as_chunks::<4>();
        words.iter_mut().zip(found).for_each(|(word, bytes)| *word = u32::from_le_bytes(*bytes));
        // One of the old kind has only four.
        (found.len() >= WORDS / 2).then_some(Frame(words))
    }

    fn is_valid(self) -> bool {
        self.0[0] >> 31 == 0
    }

    fn header_bytes(self) -> u64 {
        if self.0[0] >> 30 & 1 == 1 { LONGEST / 2 } else { LONGEST }
    }

    /// Since the epoch.
    fn seconds(self) -> u64 {
        (self.0[0] & 0x3fff_ffff).into()
    }

    /// Half years since 2000.
    fn epoch(self) -> u32 {
        self.0[1] >> 24 & 0x3f
    }

    /// Within the second.
    fn number(self) -> u64 {
        (self.0[1] & 0xff_ffff).into()
    }

    fn channels(self) -> u64 {
        1 << (self.0[2] >> 24 & 0x1f)
    }

    fn bytes(self) -> u64 {
        u64::from(self.0[2] & 0xff_ffff) * 8
    }

    fn is_complex(self) -> bool {
        self.0[3] >> 31 == 1
    }

    fn bits(self) -> u64 {
        u64::from(self.0[3] >> 26 & 0x1f) + 1
    }

    fn thread(self) -> u16 {
        (self.0[3] >> 16 & 0x3ff) as u16
    }

    /// Which additional words it has. Those of the old kind have none.
    fn extension(self) -> u32 {
        if self.header_bytes() < LONGEST { 0 } else { self.0[4] >> 24 }
    }

    /// Whether another frame can be one of the same recording.
    fn is_like(self, other: Frame) -> bool {
        // All but the validity, seconds and number, the thread, and the additional words.
        const SAME: [u32; 4] = [0x4000_0000, 0x3f00_0000, 0xffff_ffff, 0xfc00_ffff];
        SAME.iter().zip(self.0.iter().zip(other.0)).all(|(mask, (one, other))| one & mask == other & mask)
    }
}

/// The frames of a file. A place is a moment for which each thread has a frame, and the first one is 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Frames {
    first: Frame,
    /// The names of the threads, in their order along the axis.
    pub threads: Vec<u16>,
    /// The bytes of a frame, and of its header.
    pub size: u64,
    pub header: u64,
    /// The samples of a frame.
    pub samples: u64,
    /// The frames that the file has, whole ones only.
    count: u64,
    /// The frames of a second, if the file tells.
    rate: Option<u64>,
}

/// How good a frame of a thread at a place is. Several can have the same number in their headers. The one that is where
/// it should be if none was lost is better than the others, then one with numbers that mean something, and then the
/// first one. So everybody finds the same one, whatever else was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Rank {
    is_at_home: bool,
    is_valid: bool,
}

/// A frame of a thread at a place.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    rank: Rank,
    at: usize,
}

impl Found {
    /// The byte behind its header, from the first one of those that were read, unless its header says that its numbers
    /// mean nothing.
    pub fn numbers(self) -> Option<usize> {
        self.rank.is_valid.then_some(self.at)
    }
}

impl Frames {
    fn frame(&self, file: &dyn Source, i: u64) -> Result<Frame> {
        self.checked(&up_to(file, i * self.size, self.header)?, i)
    }

    fn checked(&self, bytes: &[u8], i: u64) -> Result<Frame> {
        let frame = Frame::of(bytes).filter(|frame| frame.is_like(self.first));
        frame.map_or_else(|| damaged(format!("the header of its frame {i} is not like that of the first one")), Ok)
    }

    /// The place of a frame. A damaged file can have one before the first one.
    fn place(&self, frame: Frame) -> i64 {
        // Without a rate, all are from the same second. None of these numbers has more than 30 bits.
        let rate = self.rate.unwrap_or(1 << 24) as i64;
        (frame.seconds() as i64 - self.first.seconds() as i64) * rate + frame.number() as i64
            - self.first.number() as i64
    }

    /// The first frame for which this is not true. It has to be true for all in front of some frame.
    fn first_not(&self, file: &dyn Source, is_before: impl Fn(Frame) -> bool) -> Result<u64> {
        let (mut low, mut high) = (0, self.count);
        while low < high {
            let middle = low + (high - low) / 2;
            if is_before(self.frame(file, middle)?) { low = middle + 1 } else { high = middle }
        }
        Ok(low)
    }

    /// The bytes that have all frames of these places, if none is missing.
    pub fn bytes(&self, places: Range<u64>) -> Range<u64> {
        let byte = |place: u64| place.saturating_mul(self.threads.len() as u64).min(self.count) * self.size;
        byte(places.start)..byte(places.end)
    }

    /// The bytes that have them also if frames before them are missing, and if some come too early or too late.
    pub fn bytes_around(&self, file: &dyn Source, places: Range<u64>) -> Result<Range<u64>> {
        let slack = SLACK * self.threads.len() as u64;
        let start = self.first_not(file, |frame| self.place(frame) < places.start as i64)?;
        let end = self.first_not(file, |frame| self.place(frame) < places.end as i64)?;
        Ok(start.saturating_sub(slack) * self.size..end.max(start).saturating_add(slack).min(self.count) * self.size)
    }

    fn rank(&self, frame: Frame, i: u64, place: u64) -> Rank {
        Rank { is_at_home: i / self.threads.len() as u64 == place, is_valid: frame.is_valid() }
    }

    /// Look for the frames of these places in bytes of the file, and write down where they are: all threads of the
    /// first place, then those of the next one. Without `anywhere`, only those count that are where they should be.
    pub fn find(
        &self,
        bytes: &[u8],
        start: u64,
        places: Range<u64>,
        anywhere: bool,
        found: &mut [Option<Found>],
    ) -> Result<()> {
        found.fill(None);
        for (i, bytes) in bytes.chunks_exact(self.size as usize).enumerate() {
            let number = start / self.size + i as u64;
            let frame = self.checked(bytes, number)?;
            let place = u64::try_from(self.place(frame)).ok().filter(|place| places.contains(place));
            let (Some(place), Ok(thread)) = (place, self.threads.binary_search(&frame.thread())) else { continue };
            let found = &mut found[(place - places.start) as usize * self.threads.len() + thread];
            let rank = self.rank(frame, number, place);
            if (anywhere || rank.is_at_home) && found.is_none_or(|found| found.rank < rank) {
                *found = Some(Found { rank, at: i * self.size as usize + self.header as usize });
            }
        }
        Ok(())
    }

    /// For each of the first `places`, whether all threads have a frame there that is valid.
    pub fn there(&self, file: &Arc<dyn Origin>, places: u64) -> Result<Vec<bool>> {
        let threads = self.threads.len();
        // The best rank that was found for each, as a number that is odd if it is valid. 0 is for none.
        let there: Vec<AtomicU8> = (0..places as usize * threads).map(|_| AtomicU8::new(0)).collect();
        let at_once = PART.div_ceil(self.size);
        let parts: Vec<u64> = (0..self.count).step_by(at_once as usize).collect();
        let range = |first: u64| first * self.size..(first + at_once).min(self.count) * self.size;
        let ask = |i: usize| file.prepare(range(i as u64 * at_once));
        each_part(parts, PART as usize, pool::available(), ask, |first| {
            let bytes = file.read_range(range(first))?;
            for (i, bytes) in (first..).zip(bytes.chunks_exact(self.size as usize)) {
                let frame = self.checked(bytes, i)?;
                let place = usize::try_from(self.place(frame));
                if let (Ok(place), Ok(thread)) = (place, self.threads.binary_search(&frame.thread()))
                    && let Some(there) = there.get(place.saturating_mul(threads).saturating_add(thread))
                {
                    let Rank { is_at_home, is_valid } = self.rank(frame, i, place as u64);
                    there.fetch_max(2 + 2 * u8::from(is_at_home) + u8::from(is_valid), Relaxed);
                }
            }
            Ok(())
        })?;
        let is_there = |there: &AtomicU8| there.load(Relaxed) % 2 == 1;
        Ok(there.chunks_exact(threads).map(|threads| threads.iter().all(is_there)).collect())
    }

    /// The threads, from the first frames, and the earliest of these.
    fn begin(&mut self, file: &dyn Source) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        while (frames.len() as u64) < self.count.min(4 * self.threads.len() as u64 + 16) {
            let frame = self.frame(file, frames.len() as u64)?;
            if let Err(place) = self.threads.binary_search(&frame.thread()) {
                self.threads.insert(place, frame.thread());
            }
            if (frame.seconds(), frame.number()) < (self.first.seconds(), self.first.number()) {
                self.first = frame;
            }
            frames.push(frame);
        }
        Ok(frames)
    }

    /// The frames of a second. The highest number of a frame tells, right before the next second begins.
    fn rate_from_numbers(&self, file: &dyn Source) -> Result<Option<u64>> {
        let last = self.frame(file, self.count - 1)?.seconds();
        let mut highest = None;
        for second in (self.first.seconds()..last).take(2) {
            let end = self.first_not(file, |frame| frame.seconds() <= second)?;
            for i in end.saturating_sub(SLACK.min(4) * self.threads.len() as u64)..end {
                let frame = self.frame(file, i)?;
                highest = highest.max((frame.seconds() == second).then(|| frame.number()));
            }
        }
        Ok(highest.map(|number| number + 1))
    }
}

/// The samples of a second that the additional words of a header say.
fn samples_per_second(frame: Frame) -> Option<u64> {
    let word = u64::from(frame.0[4]);
    let unit = if word >> 23 & 1 == 1 { 1_000_000 } else { 1000 };
    // They have the width of the band, for which real numbers need two samples.
    let rate = (word & 0x7f_ffff) * unit * if frame.is_complex() { 1 } else { 2 };
    (matches!(frame.extension(), 1 | 3 | 4) && rate > 0).then_some(rate)
}

/// The format has no letters that all files begin with. So this looks at the first two frames, which have to be alike.
pub fn is_one(file: &dyn Source, head: &[u8]) -> Result<bool> {
    let Some(first) = Frame::of(head) else { return Ok(false) };
    let size = first.bytes();
    if size <= first.header_bytes() || size > file.size() || first.channels() > size * 8 {
        return Ok(false);
    }
    let second = Frame::of(&up_to(file, size, LONGEST)?);
    Ok(second.map_or(size == file.size(), |second| second.is_like(first)))
}

pub fn layout(file: &dyn Source) -> Result<Layout> {
    let Some(first) = Frame::of(&up_to(file, 0, LONGEST)?) else { return damaged("it has no whole frame") };
    let (channels, bits) = (first.channels(), first.bits());
    if !matches!(bits, 1 | 2 | 4 | 8) {
        return unsupported(format!("numbers of {bits} bits in a file of VDIF"));
    }
    if first.extension() == 0xab {
        return unsupported("this file of VDIF has the numbers of a Mark 5B recorder, which are not read");
    }
    let parts = if first.is_complex() { 2 } else { 1 };
    let (size, header) = (first.bytes(), first.header_bytes());
    let samples = (size - header) * 8 / (channels * parts * bits);
    if samples == 0 || samples * channels * parts * bits != (size - header) * 8 {
        return unsupported("a frame of this file does not end with a whole sample");
    }
    let count = file.size() / size;
    let mut frames = Frames { first, threads: vec![], size, header, samples, count, rate: None };
    let begin = frames.begin(file)?;
    let threads = frames.threads.len() as u64;
    if threads > MOST_THREADS {
        return damaged("it has an impossible number of threads");
    }
    frames.rate = match samples_per_second(first).filter(|rate| rate.is_multiple_of(samples)) {
        Some(rate) => Some(rate / samples),
        None => frames.rate_from_numbers(file)?,
    };
    if begin.iter().any(|frame| frames.place(*frame) > SLACK as i64) {
        return unsupported("the threads of this file have different clocks, or it has a large gap at its beginning");
    }
    // The last place that all threads have, or any of them if one has stopped before.
    let last = count.saturating_sub(4 * threads)..count;
    let mut ends = vec![-1; frames.threads.len()];
    for i in last {
        let frame = frames.frame(file, i)?;
        if frames.rate.is_some_and(|rate| frame.number() >= rate) {
            return damaged("it has more frames in a second than its header says");
        }
        if let Ok(thread) = frames.threads.binary_search(&frame.thread()) {
            ends[thread] = frames.place(frame).max(ends[thread]);
        }
    }
    let end = ends.iter().copied().min().filter(|end| *end >= 0).or(ends.iter().copied().max()).unwrap_or(-1);
    let places = u64::try_from(end + 1).unwrap_or(0);
    if places.saturating_mul(threads) > 2 * count + SLACK * threads {
        return damaged("most of its frames are missing");
    }
    let step = frames.rate.map(|rate| 1.0 / (rate * samples) as f64);
    let first = frames.first;
    let day = day_of(2000 + i64::from(first.epoch() / 2), if first.epoch().is_multiple_of(2) { 1 } else { 7 }, 1);
    let start = Moment::of(day, first.seconds() as f64);
    Ok(Layout {
        format: Format::Vdif,
        step,
        // Without a rate, nobody knows when within the second.
        start: match step {
            Some(step) => Some(start.later((first.number() * samples) as f64 * step)),
            None => (first.number() == 0).then_some(start),
        },
        headers: vec![header_of(first)],
        shape: [places * samples, threads, channels, parts],
        last: if parts == 2 { Last::Parts } else { Last::Nothing },
        bits,
        dtype: DType::UInt8,
        is_big: false,
        // All threads are in frames of their own.
        strides: [channels * parts, 0, parts, 1],
        blocks: Blocks::Frames(frames),
        overlap: 0,
        table: None,
        levels: Levels::Table(levels(bits)),
        frequencies: Frequencies::Unknown,
    })
}

/// With the names that the format itself uses for its fields.
fn header_of(frame: Frame) -> Header {
    let station = (frame.0[3] & 0xffff) as u16;
    let letters = station.to_be_bytes();
    let station = if letters.iter().all(u8::is_ascii_graphic) {
        Value::Text(letters.map(char::from).iter().collect())
    } else {
        Value::Int(station.into())
    };
    let int = |number: u64| Value::Int(number as i64);
    let mut fields = vec![
        ("legacy_mode", Value::Bool(frame.header_bytes() < LONGEST)),
        ("ref_epoch", int(frame.epoch().into())),
        ("seconds", int(frame.seconds())),
        ("frame_nr", int(frame.number())),
        ("vdif_version", int(u64::from(frame.0[2] >> 29))),
        ("frame_length", int(frame.bytes())),
        ("nchan", int(frame.channels())),
        ("bits_per_sample", int(frame.bits())),
        ("complex_data", Value::Bool(frame.is_complex())),
        ("station", station),
    ];
    if frame.header_bytes() == LONGEST {
        fields.push(("edv", int(frame.extension().into())));
        fields.extend(
            ["word4", "word5", "word6", "word7"]
                .into_iter()
                .zip(&frame.0[4..])
                .map(|(name, word)| (name, int((*word).into()))),
        );
    }
    Header(fields.into_iter().map(|(name, value)| (name.into(), value)).collect())
}
