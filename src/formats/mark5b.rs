//! Voltages of a Mark 5B recorder: frames of 10016 bytes, each with a header that says which moment it is from, but not
//! how many channels there are, or bits.

use bolide_base::{DType, Error, Result, Source};

use crate::formats::vdif;
use crate::frames::{Frame, Frames, Kind, Sizes, rate_of};
use crate::header::{Header, Moment, Value, damaged, up_to};
use crate::layout::{Blocks, Format, Frequencies, Hints, Last, Layout, Levels};

/// Each header begins with this.
const SYNC: [u8; 4] = 0xABAD_DEEDu32.to_le_bytes();
/// The bytes of a header, and of a frame with it.
pub const HEADER: u64 = 16;
const SIZE: u64 = 10_016;
/// What a frame has instead of numbers if there were none.
const FILL: [u8; 4] = 0x1122_3344u32.to_le_bytes();
/// Of the date, a header only has the last three digits.
const DAYS: i64 = 1000;
pub const PERIOD: i64 = DAYS * 86_400;

/// The voltages for numbers of 1 and 2 bits. The lower one of two bits is the sign.
pub fn levels(bits: u64) -> Vec<f32> {
    let levels = vdif::levels(bits);
    if bits == 1 { vec![levels[1], levels[0]] } else { [0, 2, 1, 3].map(|i| levels[i]).to_vec() }
}

/// A number whose digits have four bits each.
pub fn digits(number: u32) -> Option<i64> {
    let digits = (0..8).rev().map(|i| number >> (4 * i) & 15);
    digits.into_iter().try_fold(0, |all, digit| (digit < 10).then_some(10 * all + i64::from(digit)))
}

fn word(bytes: &[u8], i: usize) -> Option<u32> {
    bytes.as_chunks().0.get(i).copied().map(u32::from_le_bytes)
}

/// The header of a frame, from its first bytes. It is valid if any of the bytes behind the header have numbers.
pub fn frame(bytes: &[u8]) -> Option<Frame> {
    if !bytes.starts_with(&SYNC) {
        return None;
    }
    let (number, date) = (word(bytes, 1)? & 0x7fff, word(bytes, 2)?);
    Some(Frame {
        seconds: digits(date >> 20)? * 86_400 + digits(date & 0xf_ffff)?,
        number: number.into(),
        thread: 0,
        is_valid: bytes[HEADER as usize..].as_chunks().0.iter().any(|word| *word != FILL),
    })
}

/// The byte where the first frame begins. A file can begin anywhere.
pub fn find(file: &dyn Source) -> Result<Option<u64>> {
    let bytes = up_to(file, 0, 2 * SIZE + HEADER)?;
    let is_one = |at: usize| bytes.get(at..at + HEADER as usize).map(|bytes| frame(bytes).is_some());
    let mut places = (0..SIZE as usize).filter(|at| is_one(*at) == Some(true));
    // The next one follows it, unless the file ends there.
    Ok(places.find(|at| is_one(at + SIZE as usize).unwrap_or(true)).map(|at| at as u64))
}

pub fn layout(file: &dyn Source, at: u64, hints: &Hints) -> Result<Layout> {
    let Some(channels) = hints.channels else {
        return Err(Error::Argument(
            "a file of Mark 5B does not say how many channels it has. Give channels=, also bits= if its numbers do not \
             have 2, and step= if it is shorter than a second"
                .into(),
        ));
    };
    let bits = hints.bits.unwrap_or(2);
    let streams = channels.saturating_mul(bits);
    if !matches!(bits, 1 | 2) || !streams.is_power_of_two() || streams > 32 {
        return Err(Error::Argument(format!("a file of Mark 5B cannot have {channels} channels with {bits} bits")));
    }
    let samples = (SIZE - HEADER) * 8 / streams;
    let rate = hints.step.map(|step| rate_of(step, samples)).transpose()?;
    let sizes = Sizes { at, size: SIZE, before: HEADER, samples, hidden: 0, rate };
    let (frames, places) = Frames::of(file, Kind::Mark5b, sizes)?;
    let head = up_to(file, at, HEADER)?;
    let (Some(first), Some(flags), Some(fraction)) = (frame(&head), word(&head, 1), word(&head, 3)) else {
        return damaged("it has no whole frame");
    };
    let day = |day: i64| hints.day.map(|near| day + DAYS * ((near - day as f64) / DAYS as f64).round() as i64);
    let begins = frames.begins().zip(day(frames.first.seconds / 86_400));
    let int = |number: i64| Value::Int(number);
    let header = [
        ("user", int((flags >> 16).into())),
        ("internal_tvg", Value::Bool(flags >> 15 & 1 == 1)),
        ("frame_nr", int(first.number)),
        ("jday", int(first.seconds / 86_400)),
        ("seconds", int(first.seconds % 86_400)),
        ("fraction", Value::Float(digits(fraction >> 16).unwrap_or(0) as f64 / 1e4)),
    ];
    Ok(Layout {
        format: Format::Mark5b,
        step: frames.step(),
        start: begins.map(|(begins, day)| Moment::of(day, (frames.first.seconds % 86_400) as f64).later(begins)),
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
        levels: Levels::Table(levels(bits)),
        frequencies: Frequencies::Unknown,
    })
}
