//! Frames: small parts of a file, each with a header that says which moment it is from. The formats of interferometers
//! over the whole earth have them. Some can be missing, or not where they should be.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use bolide_base::{Error, Result, Source, pool};
use bolide_gather::{Origin, each_part};

use crate::formats::{mark4, mark5b, vdif};
use crate::header::{damaged, unsupported, up_to};

/// A frame can be so many frames of all threads away from its place.
const SLACK: u64 = 64;
/// A thread reads about so many bytes at a time to look for frames.
const PART: u64 = 1 << 21;
/// No recording has so many.
const MOST_THREADS: u64 = 1 << 10;

/// What the header of a frame says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Since some moment that all frames have in common.
    pub seconds: i64,
    /// Within the second.
    pub number: i64,
    pub thread: u16,
    /// Whether its numbers mean something.
    pub is_valid: bool,
}

/// What kind of headers the frames have.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// With the header of one of them. The others are like it.
    Vdif(vdif::Words),
    Mark5b,
    /// The bits of a number are in several tracks.
    Mark4(Arc<mark4::Tracks>),
}

impl Kind {
    /// The bytes of a header.
    pub fn header(&self) -> u64 {
        match self {
            Kind::Vdif(words) => words.header_bytes(),
            Kind::Mark5b => mark5b::HEADER,
            Kind::Mark4(tracks) => tracks.header_bytes(),
        }
    }

    /// The header of a frame, from its first bytes. None if it cannot be one of these. Some kinds only know from all of
    /// its bytes whether it is valid.
    fn read(&self, bytes: &[u8]) -> Option<Frame> {
        match self {
            Kind::Vdif(first) => vdif::Words::of(bytes).filter(|words| words.is_like(*first)).map(vdif::Words::frame),
            Kind::Mark5b => mark5b::frame(bytes),
            Kind::Mark4(tracks) => tracks.frame(bytes),
        }
    }

    /// The seconds after which the headers begin again.
    fn period(&self) -> Option<i64> {
        match self {
            Kind::Vdif(_) => None,
            Kind::Mark5b => Some(mark5b::PERIOD),
            Kind::Mark4(tracks) => Some(tracks.period()),
        }
    }
}

/// The frames of a file. A place is a moment for which each thread has a frame, and the first one is 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Frames {
    pub kind: Kind,
    pub first: Frame,
    /// The byte where the first one begins.
    pub at: u64,
    /// The names of the threads, in their order along the axis.
    pub threads: Vec<u16>,
    /// The bytes of a frame, and those of them in front of its numbers.
    pub size: u64,
    pub before: u64,
    /// The samples of a frame, and how many of them at its beginning have a header in their place.
    pub samples: u64,
    pub hidden: u64,
    /// The frames that the file has, whole ones only.
    count: u64,
    /// The frames of a second, if the file tells.
    pub rate: Option<u64>,
}

/// How large the frames of a file are, and what else its first header says. [`Frames`] explains the names.
pub struct Sizes {
    pub at: u64,
    pub size: u64,
    pub before: u64,
    pub samples: u64,
    pub hidden: u64,
    pub rate: Option<u64>,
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
    /// The frames of a file, and how many places they have. The headers of the first and the last ones tell which
    /// threads there are, and when they end.
    pub fn of(file: &dyn Source, kind: Kind, sizes: Sizes) -> Result<(Frames, u64)> {
        let Sizes { at, size, before, samples, hidden, rate } = sizes;
        let count = file.size().saturating_sub(at) / size;
        let first = Frame { seconds: 0, number: 0, thread: 0, is_valid: true };
        let mut frames = Frames { kind, first, at, threads: vec![], size, before, samples, hidden, count, rate };
        let begin = frames.begin(file)?;
        let threads = frames.threads.len() as u64;
        if threads > MOST_THREADS {
            return damaged("it has an impossible number of threads");
        }
        if rate.is_none() {
            frames.rate = frames.rate_from_numbers(file)?;
        }
        if begin.iter().any(|frame| frames.place(*frame) > SLACK as i64) {
            return unsupported(
                "the threads of this file have different clocks, or it has a large gap at its beginning",
            );
        }
        // The last place that all threads have, or any of them if one has stopped before.
        let last = count.saturating_sub(4 * threads)..count;
        let mut ends = vec![-1; frames.threads.len()];
        for i in last {
            let frame = frames.frame(file, i)?;
            if frames.rate.is_some_and(|rate| frame.number as u64 >= rate) {
                return damaged("it has more frames in a second than there should be");
            }
            if let Ok(thread) = frames.threads.binary_search(&frame.thread) {
                ends[thread] = frames.place(frame).max(ends[thread]);
            }
        }
        let end = ends.iter().copied().min().filter(|end| *end >= 0).or(ends.iter().copied().max()).unwrap_or(-1);
        let places = u64::try_from(end + 1).unwrap_or(0);
        if places.saturating_mul(threads) > 2 * count + SLACK * threads {
            return damaged("most of its frames are missing");
        }
        Ok((frames, places))
    }

    /// The threads, from the first frames, and the earliest of these.
    fn begin(&mut self, file: &dyn Source) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        while (frames.len() as u64) < self.count.min(4 * self.threads.len() as u64 + 16) {
            let frame = self.frame(file, frames.len() as u64)?;
            if let Err(place) = self.threads.binary_search(&frame.thread) {
                self.threads.insert(place, frame.thread);
            }
            if frames.is_empty() || (self.seconds(frame), frame.number) < (0, self.first.number) {
                self.first = frame;
            }
            frames.push(frame);
        }
        if frames.is_empty() { damaged("it has no whole frame") } else { Ok(frames) }
    }

    /// The frames of a second. The highest number of a frame tells, right before the next second begins.
    fn rate_from_numbers(&self, file: &dyn Source) -> Result<Option<u64>> {
        let last = self.seconds(self.frame(file, self.count - 1)?);
        let mut highest = None;
        for second in (0..last).take(2) {
            let end = self.first_not(file, |frame| self.seconds(frame) <= second)?;
            for i in end.saturating_sub(SLACK.min(4) * self.threads.len() as u64)..end {
                let frame = self.frame(file, i)?;
                highest = highest.max((self.seconds(frame) == second).then_some(frame.number));
            }
        }
        Ok(highest.map(|number| number as u64 + 1))
    }

    /// Seconds from one sample to the next.
    pub fn step(&self) -> Option<f64> {
        self.rate.map(|rate| 1.0 / (rate * self.samples) as f64)
    }

    /// When within its second the first one begins. Without a rate, nobody knows, but for the first one of a second.
    pub fn begins(&self) -> Option<f64> {
        let samples = self.first.number as f64 * self.samples as f64;
        self.step().map(|step| samples * step).or((self.first.number == 0).then_some(0.0))
    }

    fn frame(&self, file: &dyn Source, i: u64) -> Result<Frame> {
        self.checked(&up_to(file, self.at + i * self.size, self.kind.header())?, i)
    }

    fn checked(&self, bytes: &[u8], i: u64) -> Result<Frame> {
        let frame = self.kind.read(bytes);
        frame.map_or_else(|| damaged(format!("the header of its frame {i} is not like that of the first one")), Ok)
    }

    /// The seconds from the first frame to this one.
    fn seconds(&self, frame: Frame) -> i64 {
        let seconds = frame.seconds - self.first.seconds;
        // What seems to be long before the first one is from the time when the headers have begun again.
        self.kind.period().map_or(seconds, |period| (seconds + period / 2).rem_euclid(period) - period / 2)
    }

    /// The place of a frame. A damaged file can have one before the first one.
    fn place(&self, frame: Frame) -> i64 {
        // Without a rate, all are from the same second. A damaged file can have any numbers.
        let rate = self.rate.unwrap_or(1 << 24) as i64;
        self.seconds(frame).saturating_mul(rate).saturating_add(frame.number - self.first.number)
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

    /// The bytes that have these frames, or those of them that are there.
    fn bytes_of(&self, frames: Range<u64>) -> Range<u64> {
        let byte = |frame: u64| self.at + frame.min(self.count) * self.size;
        byte(frames.start)..byte(frames.end)
    }

    /// The bytes that have all frames of these places, if none is missing.
    pub fn bytes(&self, places: Range<u64>) -> Range<u64> {
        let frame = |place: u64| place.saturating_mul(self.threads.len() as u64);
        self.bytes_of(frame(places.start)..frame(places.end))
    }

    /// The bytes that have them also if frames before them are missing, and if some come too early or too late.
    pub fn bytes_around(&self, file: &dyn Source, places: Range<u64>) -> Result<Range<u64>> {
        let slack = SLACK * self.threads.len() as u64;
        let start = self.first_not(file, |frame| self.place(frame) < places.start as i64)?;
        let end = self.first_not(file, |frame| self.place(frame) < places.end as i64)?;
        Ok(self.bytes_of(start.saturating_sub(slack)..end.max(start).saturating_add(slack)))
    }

    fn rank(&self, frame: Frame, i: u64, place: u64) -> Rank {
        Rank { is_at_home: i / self.threads.len() as u64 == place, is_valid: frame.is_valid }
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
            let number = (start - self.at) / self.size + i as u64;
            let frame = self.checked(bytes, number)?;
            let place = u64::try_from(self.place(frame)).ok().filter(|place| places.contains(place));
            let (Some(place), Ok(thread)) = (place, self.threads.binary_search(&frame.thread)) else { continue };
            let found = &mut found[(place - places.start) as usize * self.threads.len() + thread];
            let rank = self.rank(frame, number, place);
            if (anywhere || rank.is_at_home) && found.is_none_or(|found| found.rank < rank) {
                *found = Some(Found { rank, at: i * self.size as usize + self.before as usize });
            }
        }
        Ok(())
    }

    /// The samples of the first `places` that some thread does not have, or whose frame is not valid.
    pub fn lost(&self, file: &Arc<dyn Origin>, places: u64) -> Result<Vec<Range<u64>>> {
        let mut lost: Vec<Range<u64>> = vec![];
        for (place, is_there) in self.there(file, places)?.into_iter().enumerate() {
            let start = place as u64 * self.samples;
            let gap = start..start + if is_there { self.hidden } else { self.samples };
            match lost.last_mut() {
                Some(last) if last.end == gap.start => last.end = gap.end,
                _ if gap.is_empty() => (),
                _ => lost.push(gap),
            }
        }
        Ok(lost)
    }

    /// For each of the first `places`, whether all threads have a frame there that is valid.
    fn there(&self, file: &Arc<dyn Origin>, places: u64) -> Result<Vec<bool>> {
        let threads = self.threads.len();
        // The best rank that was found for each, as a number that is odd if it is valid. 0 is for none.
        let there: Vec<AtomicU8> = (0..places as usize * threads).map(|_| AtomicU8::new(0)).collect();
        let at_once = PART.div_ceil(self.size);
        let parts: Vec<u64> = (0..self.count).step_by(at_once as usize).collect();
        let range = |first: u64| self.bytes_of(first..first + at_once);
        let ask = |i: usize| file.prepare(range(i as u64 * at_once));
        each_part(parts, PART as usize, pool::available(), ask, |first| {
            let bytes = file.read_range(range(first))?;
            for (i, bytes) in (first..).zip(bytes.chunks_exact(self.size as usize)) {
                let frame = self.checked(bytes, i)?;
                let place = usize::try_from(self.place(frame));
                if let (Ok(place), Ok(thread)) = (place, self.threads.binary_search(&frame.thread))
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
}

/// So many frames of `samples` are in a second, if somebody says how long a sample takes.
pub fn rate_of(step: f64, samples: u64) -> Result<u64> {
    let rate = 1.0 / (step * samples as f64);
    // Some headers have room for 24 bits.
    if (1.0..1e8).contains(&rate.round()) && (rate - rate.round()).abs() <= 1e-6 * rate {
        return Ok(rate.round() as u64);
    }
    Err(Error::Argument(format!("with step={step}, a second would not have a whole number of frames of this file")))
}
