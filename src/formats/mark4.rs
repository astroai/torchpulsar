//! Voltages of a Mark 4 recorder, as its tapes had them: 16, 32 or 64 tracks next to each other, with a bit of each at a
//! time. The bits of a number are in different tracks, and a channel can be spread over up to four of them. Every 20000
//! bits, each track has a header of 160 bits in the place of numbers, which says what the track has.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use bolide_base::{DType, Result, Source};

use crate::formats::mark5b::digits;
use crate::formats::vdif;
use crate::frames::{Frame, Frames, Kind, Sizes, rate_of};
use crate::header::{Header, Moment, Value, damaged, day_of, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Hints, Last, Layout, Levels};

/// The bits of a track in a frame, and those of its header.
const FRAME: u64 = 20_000;
const HEADER: usize = 160;
/// The words of a header, with 32 bits each. The third one has only ones.
const WORDS: usize = HEADER / 32;
const SYNC: usize = 2;
/// The headers count in steps of 1.25 ms.
const STEPS: i64 = 800;

/// What the header of a track says that it has: the sample and the bit, and which track that is.
type Track = ([u32; 2], usize);

/// Which numbers the tracks have.
#[derive(Clone, PartialEq)]
pub struct Tracks {
    /// 16, 32 or 64.
    count: usize,
    /// The samples, channels and bits that have a bit at the same time.
    samples: usize,
    channels: usize,
    bits: usize,
    /// The tracks of each number, by sample and channel. The first one has its highest bit.
    places: Vec<[u8; 2]>,
    /// For each byte of the tracks, and each of the 256 values that it can have, what it adds to each number.
    adds: Vec<u64>,
    /// The channels, by the names of what the recorder had them from.
    names: Vec<String>,
    /// The year that ends with 0 before the recording.
    decade: i64,
    /// The frames of a second, if there are two of them.
    rate: Option<i64>,
}

impl fmt::Debug for Tracks {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(to, "Tracks {:?} {:?} {} {:?}", self.places, self.names, self.decade, self.rate)
    }
}

/// The header that most tracks have. A tape can have wrong bits, and the date is the same on all of them.
fn common(bytes: &[u8], count: usize) -> Option<[u32; WORDS]> {
    let mut words = [0; WORDS];
    let bytes = bytes.get(..HEADER * count / 8)?;
    for (i, bits) in bytes.chunks_exact(count / 8).enumerate() {
        let ones = bits.iter().map(|byte| byte.count_ones()).sum::<u32>() as usize;
        words[i / 32] |= u32::from(2 * ones > count) << (31 - i % 32);
    }
    (words[SYNC] == u32::MAX && words[SYNC - 1] & 1 == 0).then_some(words)
}

/// The second word of the header of a track, which says what the track has.
fn own(bytes: &[u8], count: usize, track: usize) -> u32 {
    let bit = |i: usize| bytes[(32 + i) * count / 8 + track / 8] >> (track % 8) & 1;
    (0..32).fold(0, |word, i| word << 1 | u32::from(bit(i)))
}

/// The year within its decade, the day of the year from 0, the second of the day, and the steps of 1.25 ms.
fn date(words: [u32; WORDS]) -> Option<[i64; 4]> {
    let field = |word: usize, shift: u32, count: u32| digits(words[word] >> shift & ((1 << (4 * count)) - 1));
    let (year, day) = (field(3, 28, 1)?, field(3, 16, 3)?);
    let second = (field(3, 8, 2)? * 60 + field(3, 0, 2)?) * 60 + field(4, 24, 2)?;
    // A header has only whole milliseconds. The last digit says how many quarters there are as well.
    let milliseconds = field(4, 12, 3)?;
    let fifths = 4 * milliseconds + milliseconds % 5;
    (day > 0 && fifths % 5 == 0).then_some([year, day - 1, second, fifths / 5])
}

impl Tracks {
    /// What the tracks of a file have, from the header of a frame.
    fn of(bytes: &[u8], count: usize, day: Option<f64>) -> Result<Tracks> {
        let mut channels: BTreeMap<(u32, u32), Vec<Track>> = BTreeMap::new();
        for track in 0..count {
            let word = own(bytes, count, track);
            let field = |shift: u32, bits: u32| word >> shift & ((1 << bits) - 1);
            // The converter and its sideband, the sample, and whether this is the lower bit.
            channels.entry((field(16, 4), field(20, 1))).or_default().push(([field(22, 2), field(21, 1)], track));
        }
        let each = count / channels.len();
        let bits = if channels.values().flatten().any(|([_, bit], _)| *bit == 1) { 2 } else { 1 };
        let samples = each / bits;
        let mut order = vec![];
        for (name, mut tracks) in channels {
            tracks.sort_unstable();
            let is_whole = tracks.len() == each
                && tracks.iter().enumerate().all(|(i, (what, _))| *what == [(i / bits) as u32, (i % bits) as u32]);
            if !is_whole || !matches!(samples, 1 | 2 | 4) {
                return unsupported(
                    "the headers of the tracks do not say in a way that is known which channels they have",
                );
            }
            order.push((tracks, name));
        }
        // Other programs take all even tracks of 32 first, and those are the ones that a recorder writes first.
        order.sort_by_key(|(tracks, _)| {
            let track = tracks[0].1;
            (track / 32, if count == 16 { 0 } else { track % 2 }, track)
        });
        let mut places = vec![];
        for sample in 0..samples {
            for (tracks, _) in &order {
                let track = |bit: usize| tracks[sample * bits + bit].1 as u8;
                places.push([track(0), track(bits - 1)]);
            }
        }
        let names = order.iter().map(|(_, (converter, side))| format!("{converter}{}", ["U", "L"][*side as usize]));
        let mut tracks = Tracks {
            count,
            samples,
            channels: order.len(),
            bits,
            adds: vec![0; count / 8 * 256 * places.len() / 8],
            places,
            names: names.collect(),
            decade: 2010,
            rate: None,
        };
        tracks.fill();
        if let (Some(day), Some([year, ..])) = (day, common(bytes, count).and_then(date)) {
            // The one that is nearest.
            let far = |decade: &i64| (day_of(decade + year, 7, 1) as f64 - day).abs();
            tracks.decade =
                (1950..2100).step_by(10).min_by(|one, other| far(one).total_cmp(&far(other))).expect("some");
        }
        Ok(tracks)
    }

    fn fill(&mut self) {
        let numbers = self.places.len();
        for (number, tracks) in self.places.iter().enumerate() {
            for (bit, track) in tracks[..self.bits].iter().rev().enumerate() {
                for byte in (0..256).filter(|byte| byte >> (track % 8) & 1 == 1) {
                    let row = (usize::from(track / 8) * 256 + byte) * numbers;
                    let mut lanes = self.adds[(row + number) / 8].to_ne_bytes();
                    lanes[number % 8] |= 1 << bit;
                    self.adds[(row + number) / 8] = u64::from_ne_bytes(lanes);
                }
            }
        }
    }

    pub fn header_bytes(&self) -> u64 {
        (HEADER * self.count / 8) as u64
    }

    /// The seconds of a decade.
    pub fn period(&self) -> i64 {
        (day_of(self.decade + 10, 1, 1) - day_of(self.decade, 1, 1)) * 86_400
    }

    pub fn memory(&self) -> usize {
        8 * self.adds.len()
    }

    /// The bytes that have one bit of each track, and the numbers in them.
    pub fn word(&self) -> (u64, u64) {
        (self.count as u64 / 8, self.places.len() as u64)
    }

    /// Without a rate, frames have the number of their step of 1.25 ms.
    pub fn frame(&self, bytes: &[u8]) -> Option<Frame> {
        let words = common(bytes, self.count)?;
        let [year, day, seconds, steps] = date(words)?;
        let apart = STEPS / self.rate.unwrap_or(STEPS);
        // Four bits of each track say that the recorder found something wrong with its clock or its input.
        let is_wrong = bytes[48 * self.count / 8..52 * self.count / 8].iter().any(|byte| *byte != 0);
        (steps % apart == 0).then_some(Frame {
            seconds: (day_of(self.decade + year, 1, 1) + day) * 86_400 + seconds,
            number: steps / apart,
            thread: 0,
            is_valid: !is_wrong,
        })
    }

    /// Give each number a byte of its own.
    pub fn unpack(&self, bytes: &[u8], out: &mut [u8]) {
        match (self.count / 8, self.places.len() / 8) {
            (2, 1) => self.unpack_all::<2, 1>(bytes, out),
            (2, 2) => self.unpack_all::<2, 2>(bytes, out),
            (4, 2) => self.unpack_all::<4, 2>(bytes, out),
            (4, 4) => self.unpack_all::<4, 4>(bytes, out),
            (8, 4) => self.unpack_all::<8, 4>(bytes, out),
            (8, 8) => self.unpack_all::<8, 8>(bytes, out),
            _ => unreachable!("there are 16, 32 or 64 tracks, and one or two of them for a number"),
        }
    }

    /// `BYTES` have a bit of each track, and `LANES` times 8 is how many numbers these are.
    fn unpack_all<const BYTES: usize, const LANES: usize>(&self, bytes: &[u8], out: &mut [u8]) {
        let (rows, _) = self.adds.as_chunks::<LANES>();
        let (tables, _) = rows.as_chunks::<256>();
        let tables: &[[[u64; LANES]; 256]; BYTES] = tables.first_chunk().expect("there is one for each byte");
        let (words, _) = bytes.as_chunks::<BYTES>();
        for (word, out) in words.iter().zip(out.chunks_exact_mut(8 * LANES)) {
            let mut all = [0; LANES];
            for (byte, table) in word.iter().zip(tables) {
                all.iter_mut().zip(&table[usize::from(*byte)]).for_each(|(all, add)| *all |= add);
            }
            out.as_chunks_mut().0.iter_mut().zip(all).for_each(|(out, all)| *out = all.to_ne_bytes());
        }
    }
}

/// The byte where the first frame begins, and how many tracks there are. A file can begin anywhere.
pub fn find(file: &dyn Source) -> Result<Option<(u64, usize)>> {
    let most = (FRAME / 8 * 64 * 2 + HEADER as u64 * 8).min(file.size());
    let bytes = up_to(file, 0, most)?;
    for count in [64, 32, 16] {
        let (size, sync, zeros) = (FRAME as usize / 8 * count, SYNC * 32 * count / 8, count / 8);
        let is_one = |at: usize| common(&bytes[at..], count).and_then(date).is_some();
        let mut at = 0;
        // The bit in front of the ones is always zero, on each track.
        while let Some(ones) =
            bytes.get(at..(size + sync).min(bytes.len())).and_then(|bytes| bytes.iter().position(|byte| *byte == 255))
        {
            let begin = at + ones;
            let end = begin + bytes[begin..].iter().take(4 * count).take_while(|byte| **byte == 255).count();
            at = end;
            let is_sync = end - begin == 4 * count
                && begin >= sync
                && bytes[begin - zeros..begin].iter().all(|byte| *byte == 0)
                && is_one(begin - sync);
            // The next one follows it, unless the file ends there.
            let next = begin.wrapping_sub(sync).wrapping_add(size);
            if is_sync && (next + HEADER * count / 8 > bytes.len() || is_one(next)) {
                return Ok(Some(((begin - sync) as u64, count)));
            }
        }
    }
    Ok(None)
}

pub fn layout(file: &dyn Source, at: u64, count: usize, hints: &Hints) -> Result<Layout> {
    let size = FRAME / 8 * count as u64;
    let head = up_to(file, at, (HEADER * count / 8) as u64)?;
    let mut tracks = Tracks::of(&head, count, hints.day)?;
    // The headers of the first frames say how far they are apart.
    let mut moments = vec![];
    for i in 0..file.size().saturating_sub(at + head.len() as u64) / size + 1 {
        if i == 16 {
            break;
        }
        if let Some(frame) = tracks.frame(&up_to(file, at + i * size, head.len() as u64)?) {
            moments.push(frame.seconds * STEPS + frame.number);
        }
    }
    let samples = FRAME * tracks.samples as u64;
    let apart = moments.windows(2).map(|two| two[1] - two[0]).filter(|apart| *apart > 0).min();
    let rate = match (apart, hints.step) {
        (Some(apart), _) if STEPS % apart != 0 => return damaged("its frames have impossible dates"),
        (Some(apart), _) => Some((STEPS / apart) as u64),
        (None, Some(step)) => Some(rate_of(step, samples)?),
        (None, None) => None,
    };
    if rate.is_some_and(|rate| !(STEPS as u64).is_multiple_of(rate)) {
        return damaged("its frames have impossible dates");
    }
    tracks.rate = rate.map(|rate| rate as i64);
    let (channels, bits) = (tracks.channels as u64, tracks.bits as u64);
    let hidden = HEADER as u64 * tracks.samples as u64;
    let int = |number: i64| Value::Int(number);
    let mut header = vec![
        ("ntrack", int(count as i64)),
        ("fanout", int(tracks.samples as i64)),
        ("nchan", int(channels as i64)),
        ("bps", int(bits as i64)),
        ("converters", Value::Text(tracks.names.join(" "))),
    ];
    if let Some(words) = common(&head, count)
        && let Some([year, day, seconds, steps]) = date(words)
    {
        header.extend([
            ("system_id", int((words[1] & 0xff).into())),
            ("unit_year", int(year)),
            ("day_of_year", int(day + 1)),
            ("seconds", Value::Float(seconds as f64 + steps as f64 / STEPS as f64)),
        ]);
    }
    let (frames, places) =
        Frames::of(file, Kind::Mark4(Arc::new(tracks)), Sizes { at, size, before: 0, samples, hidden, rate })?;
    let (first, steps) = (frames.first, frames.rate.map_or(STEPS, |rate| rate as i64));
    let begins = Moment::of(first.seconds.div_euclid(86_400), first.seconds.rem_euclid(86_400) as f64)
        .later(first.number as f64 / steps as f64);
    Ok(Layout {
        format: Format::Mark4,
        step: frames.step(),
        // Of the year, a header only has the last digit.
        start: hints.day.map(|_| begins),
        headers: vec![Header(header.into_iter().map(|(name, value)| (name.into(), value)).collect())],
        shape: [places * samples, 1, channels, 1],
        last: Last::Nothing,
        bits,
        dtype: DType::UInt8,
        is_big: false,
        strides: [channels, 0, 1, 1],
        blocks: Blocks::Frames(frames),
        overlap: 0,
        table: None,
        // A single bit is set for the lower one of two voltages.
        levels: Levels::Table(if bits == 1 { vec![1.0, -1.0] } else { vdif::levels(bits) }),
        frequencies: Frequencies::Unknown,
    })
}
