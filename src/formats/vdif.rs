//! Voltages in VDIF, the format of interferometers over the whole earth. A file has small frames, each with a header
//! that says which moment and which thread it is from.

use bolide_base::{DType, Error, Result, Source};

use crate::formats::mark5b;
use crate::frames::{Frame, Frames, Kind, Sizes, rate_of};
use crate::header::{Header, Moment, Value, calendar, damaged, day_of, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Hints, Last, Layout, Levels};
use crate::write::New;

/// The words of a header that every frame has.
const WORDS: usize = 8;
const LONGEST: u64 = WORDS as u64 * 4;
/// The numbers of a frame in a new file take no more bytes, so that it fits into a packet of a network.
const PAYLOAD: u64 = 8192;
/// The first letters of the additional words that most other programs know.
const EXTENDED: u32 = 0xACAB_FEED;
/// The names in `header` that follow from the numbers of a new file.
const OWN: [&str; 14] = [
    "legacy_mode",
    "ref_epoch",
    "seconds",
    "frame_nr",
    "vdif_version",
    "frame_length",
    "nchan",
    "bits_per_sample",
    "complex_data",
    "edv",
    "word4",
    "word5",
    "word6",
    "word7",
];

/// The levels for 1, 2, 4 and 8 bits, as other programs for this format have them too. The same noise gives voltages of
/// about the same size with any number of bits.
pub fn levels(bits: u64) -> Vec<f32> {
    match bits {
        1 => vec![-1.0, 1.0],
        2 => vec![-3.316_505, -1.0, 1.0, 3.316_505],
        4 => (0..16).map(|code| (code as f32 - 8.0) / 2.95).collect(),
        _ => (0..256).map(|code| (code as f32 - 127.5) / 35.5).collect(),
    }
}

/// The header of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words([u32; WORDS]);

impl Words {
    pub fn of(bytes: &[u8]) -> Option<Words> {
        let mut words = [0; WORDS];
        let (found, _) = bytes.as_chunks::<4>();
        words.iter_mut().zip(found).for_each(|(word, bytes)| *word = u32::from_le_bytes(*bytes));
        // One of the old kind has only four.
        (found.len() >= WORDS / 2).then_some(Words(words))
    }

    fn is_valid(self) -> bool {
        self.0[0] >> 31 == 0
    }

    pub fn header_bytes(self) -> u64 {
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

    pub fn frame(self) -> Frame {
        Frame {
            seconds: self.seconds() as i64,
            number: self.number() as i64,
            thread: self.thread(),
            is_valid: self.is_valid(),
        }
    }

    /// Which additional words it has. Those of the old kind have none.
    fn extension(self) -> u32 {
        if self.header_bytes() < LONGEST { 0 } else { self.0[4] >> 24 }
    }

    /// Whether another frame can be one of the same recording.
    pub fn is_like(self, other: Words) -> bool {
        // All but the validity, seconds and number, the thread, and the additional words.
        const SAME: [u32; 4] = [0x4000_0000, 0x3f00_0000, 0xffff_ffff, 0xfc00_ffff];
        SAME.iter().zip(self.0.iter().zip(other.0)).all(|(mask, (one, other))| one & mask == other & mask)
    }
}

/// The samples of a second that the additional words of a header say.
fn samples_per_second(frame: Words) -> Option<u64> {
    let word = u64::from(frame.0[4]);
    let unit = if word >> 23 & 1 == 1 { 1_000_000 } else { 1000 };
    // They have the width of the band, for which real numbers need two samples.
    let rate = (word & 0x7f_ffff) * unit * if frame.is_complex() { 1 } else { 2 };
    (matches!(frame.extension(), 1 | 3 | 4) && rate > 0).then_some(rate)
}

/// The format has no letters that all files begin with. So this looks at the first two frames, which have to be alike.
pub fn is_one(file: &dyn Source, head: &[u8]) -> Result<bool> {
    let Some(first) = Words::of(head) else { return Ok(false) };
    let size = first.bytes();
    if size <= first.header_bytes() || size > file.size() || first.channels() > size * 8 {
        return Ok(false);
    }
    let second = Words::of(&up_to(file, size, LONGEST)?);
    Ok(second.map_or(size == file.size(), |second| second.is_like(first)))
}

pub fn layout(file: &dyn Source, hints: &Hints) -> Result<Layout> {
    let Some(words) = Words::of(&up_to(file, 0, LONGEST)?) else { return damaged("it has no whole frame") };
    let (channels, bits) = (words.channels(), words.bits());
    // Those have the numbers of a Mark 5B recorder.
    let is_mark5b = words.extension() == 0xab;
    if !matches!(bits, 1 | 2 | 4 | 8) || (is_mark5b && bits > 2) {
        return unsupported(format!("numbers of {bits} bits in a file of VDIF"));
    }
    let parts = if words.is_complex() { 2 } else { 1 };
    let (size, before) = (words.bytes(), words.header_bytes());
    let samples = (size - before) * 8 / (channels * parts * bits);
    if samples == 0 || samples * channels * parts * bits != (size - before) * 8 {
        return unsupported("a frame of this file does not end with a whole sample");
    }
    let rate = samples_per_second(words).filter(|rate| rate.is_multiple_of(samples)).map(|rate| rate / samples);
    let rate = rate.map_or_else(|| hints.step.map(|step| rate_of(step, samples)).transpose(), |rate| Ok(Some(rate)))?;
    let sizes = Sizes { at: 0, size, before, samples, hidden: 0, rate };
    let (frames, places) = Frames::of(file, Kind::Vdif(words), sizes)?;
    let epoch = words.epoch();
    let day = day_of(2000 + i64::from(epoch / 2), if epoch.is_multiple_of(2) { 1 } else { 7 }, 1);
    Ok(Layout {
        format: Format::Vdif,
        step: frames.step(),
        start: frames.begins().map(|begins| Moment::of(day, frames.first.seconds as f64).later(begins)),
        headers: vec![header_of(words)],
        shape: [places * samples, frames.threads.len() as u64, channels, parts],
        last: if parts == 2 { Last::Parts } else { Last::Nothing },
        bits,
        dtype: DType::UInt8,
        is_big: false,
        // All threads are in frames of their own.
        strides: [channels * parts, 0, parts, 1],
        blocks: Blocks::Frames(frames),
        overlap: 0,
        table: None,
        levels: Levels::Table(if is_mark5b { mark5b::levels(bits) } else { levels(bits) }),
        frequencies: Frequencies::Unknown,
    })
}

/// With the names that the format itself uses for its fields.
fn header_of(frame: Words) -> Header {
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

/// When the frames of a new file begin.
struct Clock {
    /// Half years since 2000, and the seconds since then.
    epoch: u64,
    seconds: u64,
    /// Within the second, the number of the first one, and how many there are.
    first: u64,
    rate: u64,
}

impl Clock {
    /// None if frames with so many samples do not begin with each second, or not with the first sample.
    fn of(new: &New, start: Moment, block: u64) -> Option<Clock> {
        // Two numbers are the same if they differ by less than a tenth of a sample, or by what the date leaves open.
        let samples = 1.0 / new.step;
        let whole = samples.round();
        let rate = (whole as u64).checked_div(block)?;
        if (samples - whole).abs() > 1e-9 * samples || rate == 0 || rate * block != whole as u64 || rate > 1 << 24 {
            return None;
        }
        let place = start.seconds.fract() * rate as f64;
        let error = (0.1 + start.error * samples) / block as f64;
        let number =
            ((place - place.round()).abs() <= error.max(1e-10 * rate as f64)).then_some(place.round() as u64)?;
        let start = Moment::of(start.day, start.seconds.trunc() + (number / rate) as f64);
        let (year, month, _) = calendar(start.day);
        let is_later = month > 6;
        let day = start.day - day_of(year, if is_later { 7 } else { 1 }, 1);
        let epoch = u64::try_from((year - 2000) * 2 + i64::from(is_later)).ok().filter(|epoch| *epoch < 64)?;
        Some(Clock { epoch, seconds: day as u64 * 86_400 + start.seconds as u64, first: number % rate, rate })
    }
}

/// Whether so many samples of a thread fill the words of a frame.
fn is_whole(new: &New, block: u64) -> bool {
    (block * new.channels * new.parts * new.bits).is_multiple_of(64)
}

/// The largest frames that a packet of a network has room for, and into which all samples go, if there are any.
pub fn best_block(new: &New, samples: u64) -> u64 {
    let most = (PAYLOAD * 8 / (new.channels * new.parts * new.bits).max(1)).max(1);
    let Some(start) = new.start else { return most };
    let is_one = |block: &u64| is_whole(new, *block) && Clock::of(new, start, *block).is_some();
    let all = || (1..=most).rev().filter(is_one);
    all().find(|block| samples.is_multiple_of(*block)).or_else(|| all().next()).unwrap_or(most)
}

/// Whether a file can have such frames.
pub fn check(new: &New) -> Result<()> {
    let wrong = |what: &str| Err(Error::Argument(what.into()));
    let Some(start) = new.start else {
        return wrong("a file of VDIF needs start= or like=, because all frames have a date");
    };
    if !new.channels.is_power_of_two() || new.polarizations > 1024 {
        return unsupported("VDIF has 1, 2, 4, 8 or more channels, always twice as many, and up to 1024 polarizations");
    }
    if !(51_544..63_232).contains(&start.day) {
        return unsupported("the dates of VDIF are from 2000 to 2031");
    }
    if !is_whole(new, new.block) || new.bytes(new.block) / new.polarizations >= 1 << 26 {
        return wrong("the block has to fill a number of whole words with 64 bits");
    }
    if Clock::of(new, start, new.block).is_none() {
        return Err(Error::Argument(format!(
            "frames of {} samples do not begin with each second and with the first sample, as they have to in VDIF. \
             Choose another block=, step= or start=",
            new.block
        )));
    }
    station(new).map(|_| ())
}

/// Two letters, or a number.
fn station(new: &New) -> Result<u32> {
    let mut station = 0;
    for (name, value) in &new.headers[0] {
        station = match (&**name, value.text().map(str::as_bytes), value.int()) {
            ("station", Some(&[one, two]), _) => u32::from(u16::from_be_bytes([one, two])),
            ("station", None, Some(number @ 0..=0xffff)) => number as u32,
            (name, ..) if OWN.contains(&name) => station,
            _ => {
                return Err(Error::Argument(format!(
                    "the header of VDIF has no name {name:?} for such a value, only a station of two letters or a number"
                )));
            }
        };
    }
    Ok(station)
}

/// The frames of all threads for a block. `numbers` has those of one thread behind the other.
pub fn frames_for(new: &New, block: u64, numbers: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let clock = new.start.and_then(|start| Clock::of(new, start, new.block)).expect("the shape was checked");
    let number = clock.first + block;
    let size = numbers.len() / new.polarizations as usize;
    // Some additional words say how wide the band is, in kHz or MHz. Real numbers have two samples for each Hz.
    let samples = clock.rate * new.block * new.parts / 2;
    let width = [(1000, 0), (1_000_000, 1 << 23)].into_iter().find_map(|(unit, flag)| {
        let width = u32::try_from(samples / unit).ok().filter(|width| *width < 1 << 23)?;
        (clock.rate * new.block * new.parts == 2 * u64::from(width) * unit).then_some(1 << 24 | flag | width)
    });
    let [extension, letters] = width.map_or([0; 2], |width| [width, EXTENDED]);
    let seconds = clock.seconds + number / clock.rate;
    if seconds >= 1 << 30 {
        return unsupported("this recording is too long for VDIF");
    }
    for (thread, numbers) in numbers.chunks_exact(size).enumerate() {
        let words = [
            seconds as u32,
            (clock.epoch as u32) << 24 | (number % clock.rate) as u32,
            new.channels.ilog2() << 24 | ((size as u64 + LONGEST) / 8) as u32,
            u32::from(new.parts == 2) << 31 | (new.bits as u32 - 1) << 26 | (thread as u32) << 16 | station(new)?,
            extension,
            letters,
            0,
            0,
        ];
        out.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        out.extend_from_slice(numbers);
    }
    Ok(())
}
