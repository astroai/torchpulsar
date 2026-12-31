//! Voltages in files of PSRDADA. The header is a text of names and values, and all the rest is one block of samples.

use bolide_base::{DType, Error, Result, Source};

use crate::header::{DAY, Header, Moment, Value, calendar, damaged, day_of, float, joined, number, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels};
use crate::write::New;

/// The usual size of a header, and the largest one.
const USUAL: u64 = 4096;
const LARGEST: u64 = 1 << 24;
/// The samples that one instrument, the beamformer of MeerKAT, writes together.
const HEAP: u64 = 256;

pub fn is_one(head: &[u8]) -> bool {
    // The names can come in any order, but this one has to be there.
    header(head).int("HDR_SIZE").is_some()
}

fn header(bytes: &[u8]) -> Header {
    let text = &bytes[..bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len())];
    let mut header = Header::default();
    for line in String::from_utf8_lossy(text).lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let (name, value) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let value = value.trim();
        if !name.is_empty() {
            header.0.push((name.into(), number(value).unwrap_or_else(|| Value::Text(value.into()))));
        }
    }
    header
}

pub fn layout(file: &dyn Source) -> Result<Layout> {
    let size = header(&up_to(file, 0, USUAL)?).count("HDR_SIZE")?;
    if size > file.size().min(LARGEST) {
        return damaged("it ends within its header");
    }
    let header = header(&file.read_range(0..size)?);
    let (channels, polarizations) = (header.count_or("NCHAN", 1)?, header.count_or("NPOL", 1)?);
    let (last, parts) = match header.count_or("NDIM", 1)? {
        1 => (Last::Nothing, 1),
        2 => (Last::Parts, 2),
        parts => return unsupported(format!("samples of {parts} dimensions")),
    };
    // Floats can have a minus in front of their bits, as they do in FITS.
    let (bits, dtype) = match header.int("NBIT") {
        Some(8) => (8, DType::Int8),
        Some(16) => (16, DType::Int16),
        Some(32 | -32) => (32, DType::Float32),
        Some(bits) => return unsupported(format!("numbers of {bits} bits in a file of DADA")),
        None => return damaged("its header has no number NBIT"),
    };
    let all = [channels, polarizations, parts].iter().try_fold(1u64, |all, len| all.checked_mul(*len));
    let Some(all @ 1..=0xffff_ffff) = all else { return damaged("it has an impossible number of channels") };
    let order = header.text("ORDER").unwrap_or("TFP").to_ascii_uppercase();
    let sample = all * bits / 8;
    let samples = (file.size() - size) / sample;
    let one = Blocks::Even { at: size, apart: 0, samples, count: 1 };
    let (blocks, samples, strides) = if header.text("INSTRUMENT") == Some("MKBF") && header.get("ORDER").is_none() {
        let heaps = Blocks::Even { at: size, apart: HEAP * sample, samples: HEAP, count: samples / HEAP };
        // The last heap can be cut off.
        (heaps, samples / HEAP * HEAP, [parts, channels * HEAP * parts, HEAP * parts, 1])
    } else if order == "TPF" {
        (one, samples, [all, channels * parts, parts, 1])
    } else if order == "TFP" || channels == 1 || (polarizations == 1 && order.starts_with('T')) {
        (one, samples, [all, parts, polarizations * parts, 1])
    } else {
        return unsupported(format!("numbers in the order {order} in a file of DADA"));
    };
    let step = header.float("TSAMP").filter(|step| *step > 0.0).map(|step| step * 1e-6);
    let start = start(&header).map(|start| {
        // The files of an observation all have the date when it began.
        let before = header.float("OBS_OFFSET").unwrap_or(0.0).max(0.0) / sample as f64;
        start.later(before * step.unwrap_or(0.0))
    });
    Ok(Layout {
        format: Format::Dada,
        step,
        start,
        frequencies: Frequencies::band(&header, "FREQ", "BW", channels, file),
        blocks,
        shape: [samples, polarizations, channels, parts],
        last,
        bits,
        dtype,
        is_big: false,
        strides,
        overlap: header.count_or("OBS_OVERLAP", 0)? / sample,
        table: None,
        levels: Levels::Same,
        headers: vec![header],
    })
}

fn start(header: &Header) -> Option<Moment> {
    let start = header.text("UTC_START").and_then(moment_of);
    start
        .map(|start| start.later(header.float("PICOSECONDS").unwrap_or(0.0) * 1e-12))
        // This one has them already.
        .or_else(|| header.float("MJD_START").and_then(Moment::of_date))
}

/// From a date such as `2013-07-02-01:37:40.5`.
fn moment_of(text: &str) -> Option<Moment> {
    let (day, time) = text.split_at_checked(10)?;
    let mut day = day.split('-').map(|number| number.parse::<i64>().ok());
    let mut time =
        time.get(1..)?.split(':').map(|number| number.parse::<f64>().ok().filter(|n| (0.0..61.0).contains(n)));
    let (year, month, day) = (day.next()??, day.next()??, day.next()??);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let seconds = (time.next()?? * 60.0 + time.next()??) * 60.0 + time.next()??;
    Some(Moment::of(day_of(year, month, day), seconds))
}

/// The header of a new file with so many samples.
pub fn header_for(new: &New, samples: u64) -> Result<Vec<u8>> {
    const OWN: [&str; 18] = [
        "HEADER",
        "HDR_SIZE",
        "NBIT",
        "NDIM",
        "NPOL",
        "NCHAN",
        "TSAMP",
        "FREQ",
        "BW",
        "UTC_START",
        "MJD_START",
        "PICOSECONDS",
        "OBS_OFFSET",
        "OBS_OVERLAP",
        "ORDER",
        "FILE_SIZE",
        "BYTES_PER_SECOND",
        "RESOLUTION",
    ];
    let int = |number: u64| Value::Int(number as i64);
    let mut own = vec![
        ("HEADER", Value::Text("DADA".into())),
        ("HDR_VERSION", Value::Text("1.0".into())),
        ("DADA_VERSION", Value::Text("1.0".into())),
        ("HDR_SIZE", int(USUAL)),
        ("NBIT", int(new.bits)),
        ("NDIM", int(new.parts)),
        ("NPOL", int(new.polarizations)),
        ("NCHAN", int(new.channels)),
        ("TSAMP", Value::Float(new.step * 1e6)),
        ("ORDER", Value::Text("TFP".into())),
        ("RESOLUTION", int(new.bytes(1))),
        ("FILE_SIZE", int(new.bytes(samples))),
        ("OBS_OFFSET", int(0)),
        ("OBS_OVERLAP", int(0)),
    ];
    if let Some((middle, width)) = new.middle()? {
        own.extend([("FREQ", Value::Float(middle)), ("BW", Value::Float(width))]);
    }
    if let Some(start) = new.start {
        // The time of this format has whole seconds, and some programs take the date instead.
        let mut picoseconds = (start.seconds.fract() * 1e12).round() as i64;
        let mut whole = Moment::of(start.day, start.seconds.floor());
        if picoseconds == 1_000_000_000_000 {
            (picoseconds, whole) = (0, whole.later(1.0));
        }
        let ((year, month, day), seconds) = (calendar(whole.day), whole.seconds as i64);
        let time = format!("{:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
        own.push(("UTC_START", Value::Text(format!("{year:04}-{month:02}-{day:02}-{time}"))));
        own.push(("PICOSECONDS", Value::Int(picoseconds)));
        let date = format!("{:.15}", start.seconds / DAY);
        own.push(("MJD_START", Value::Text(format!("{}{}", start.day, &date[1..]))));
    }
    let mut text = String::new();
    for (name, value) in joined(own, &new.headers[0], |name| OWN.contains(&name)) {
        let value = match value {
            Value::Bool(value) => i64::from(value).to_string(),
            Value::Int(value) => value.to_string(),
            Value::Float(value) => float(value),
            Value::Text(value) => value,
        };
        if name.is_empty()
            || name.contains(char::is_whitespace)
            || value.contains(['#', '\n', '\0'])
            || name.contains('#')
        {
            return Err(Error::Argument(format!("the header of DADA cannot have {name:?} with such a value")));
        }
        text += &format!("{name:<16} {value}\n");
    }
    if text.len() as u64 >= USUAL {
        return Err(Error::Argument(format!("a header of DADA has less than {USUAL} letters")));
    }
    let mut header = text.into_bytes();
    header.resize(USUAL as usize, 0);
    Ok(header)
}
