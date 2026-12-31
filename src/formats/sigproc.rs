//! Filterbank files and time series of SIGPROC.

use bolide_base::{DType, Error, Result, Source};

use crate::header::{Header, Moment, Reader, Value, damaged, joined, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels};
use crate::write::New;

const INTS: [&str; 12] = [
    "telescope_id",
    "machine_id",
    "data_type",
    "barycentric",
    "pulsarcentric",
    "nbits",
    "nsamples",
    "nchans",
    "nifs",
    "nbeams",
    "ibeam",
    "nbins",
];
const FLOATS: [&str; 10] =
    ["az_start", "za_start", "src_raj", "src_dej", "tstart", "tsamp", "fch1", "foff", "refdm", "period"];
const TEXTS: [&str; 2] = ["rawdatafile", "source_name"];

/// The longest header. Only a table of frequencies makes one long.
const LONGEST: u64 = 1 << 20;

pub fn layout(file: &dyn Source) -> Result<Layout> {
    let bytes = up_to(file, 0, LONGEST)?;
    let mut reader = Reader::new(&bytes);
    let mut header = Header::default();
    let mut frequencies = vec![];
    reader.text()?;
    loop {
        let name = reader.text()?;
        let value = match name.as_str() {
            "HEADER_END" => break,
            "FREQUENCY_START" | "FREQUENCY_END" => continue,
            "fchannel" => {
                frequencies.push(reader.float()?);
                continue;
            }
            name if INTS.contains(&name) => Value::Int(reader.int()?),
            name if FLOATS.contains(&name) => Value::Float(reader.float()?),
            name if TEXTS.contains(&name) => Value::Text(reader.text()?),
            "npuls" => Value::Int(i64::from_le_bytes(reader.take()?)),
            "signed" => Value::Int(i8::from_le_bytes(reader.take()?).into()),
            // Nobody knows how many bytes follow such a name.
            _ => return unsupported(format!("the header of this file has the unknown name {name:?}")),
        };
        header.0.push((name, value));
    }
    if header.int("nbins").is_some_and(|bins| bins > 1) {
        return unsupported("this file of SIGPROC has folded pulses, which are not read");
    }
    let channels = header.count("nchans")?;
    let polarizations = header.count_or("nifs", 1)?;
    let bits = header.count("nbits")?;
    let is_signed = header.int("signed").is_some_and(|signed| signed != 0);
    let dtype = match (bits, is_signed) {
        (1 | 2 | 4 | 8, false) => DType::UInt8,
        (8, true) => DType::Int8,
        (16, false) => DType::UInt16,
        (16, true) => DType::Int16,
        (32, _) => DType::Float32,
        _ => return unsupported(format!("numbers of {bits} bits")),
    };
    let sample = channels.checked_mul(polarizations).and_then(|count| count.checked_mul(bits));
    let Some(sample @ 1..) = sample else { return damaged("it has an impossible number of channels") };
    // A time series can have so few bits that a byte has several samples.
    if !sample.is_multiple_of(8) && channels * polarizations > 1 {
        return unsupported("a sample of this file does not end with a whole byte");
    }
    let at = reader.at as u64;
    // The number in the header is often wrong, also in files of SIGPROC itself, so the length of the file counts.
    let samples = file.size().saturating_sub(at).saturating_mul(8) / sample;
    let mut frequencies = Frequencies::listed(frequencies);
    if frequencies == Frequencies::Unknown
        && let (Some(first), Some(step)) = (header.float("fch1"), header.float("foff"))
    {
        frequencies = Frequencies::even(first, step, channels, file);
    }
    Ok(Layout {
        format: Format::Sigproc,
        step: header.float("tsamp"),
        start: header.float("tstart").and_then(Moment::of_date),
        headers: vec![header],
        shape: [samples, polarizations, channels, 1],
        last: Last::Nothing,
        bits,
        dtype,
        is_big: false,
        blocks: Blocks::Even { at, apart: 0, samples, count: 1 },
        strides: [polarizations * channels, channels, 1, 1],
        overlap: 0,
        table: None,
        levels: Levels::Same,
        frequencies,
    })
}

/// The names of what follows from the numbers, and some that are not true for a new file.
pub const OWN: [&str; 11] =
    ["nchans", "nifs", "nbits", "signed", "tsamp", "tstart", "fch1", "foff", "nsamples", "nbins", "npuls"];

/// Whether a header can have such a name.
pub fn knows(name: &str) -> bool {
    OWN.contains(&name) || INTS.contains(&name) || FLOATS.contains(&name) || TEXTS.contains(&name)
}

/// What a header says about the numbers of a new file.
pub fn own(new: &New) -> Result<Vec<(&'static str, Value)>> {
    let int = |number: u64| Value::Int(number as i64);
    // Most programs want to have these.
    let mut own = vec![
        ("telescope_id", int(0)),
        ("machine_id", int(0)),
        // Time series have another number than channels.
        ("data_type", int(if new.channels == 1 { 2 } else { 1 })),
        ("nchans", int(new.channels)),
        ("nifs", int(new.polarizations)),
        ("nbits", int(new.bits)),
        ("tsamp", Value::Float(new.step)),
    ];
    if new.dtype.name().starts_with("int") {
        own.push(("signed", int(1)));
    }
    if let Some((first, step)) = new.band()? {
        own.extend([("fch1", Value::Float(first)), ("foff", Value::Float(step))]);
    }
    own.extend(new.start.map(|start| ("tstart", Value::Float(start.date()))));
    Ok(own)
}

/// The header of a new file.
pub fn header_for(new: &New) -> Result<Vec<u8>> {
    let mut header = vec![];
    let text = |header: &mut Vec<u8>, text: &str| {
        header.extend((text.len() as i32).to_le_bytes());
        header.extend(text.as_bytes());
    };
    text(&mut header, "HEADER_START");
    for (name, value) in joined(own(new)?, &new.headers[0], |name| OWN.contains(&name)) {
        text(&mut header, &name);
        let known = (INTS.contains(&&*name), FLOATS.contains(&&*name), TEXTS.contains(&&*name));
        match (known, value.int().and_then(|number| i32::try_from(number).ok()), value.float(), value.text()) {
            _ if name == "signed" => header.push(1),
            ((true, ..), Some(number), ..) => header.extend(number.to_le_bytes()),
            ((_, true, _), _, Some(number), _) => header.extend(number.to_le_bytes()),
            ((.., true), .., Some(value)) if value.len() < 80 => text(&mut header, value),
            _ => {
                return Err(Error::Argument(format!("the header of SIGPROC has no name {name:?} for such a value")));
            }
        }
    }
    text(&mut header, "HEADER_END");
    Ok(header)
}
