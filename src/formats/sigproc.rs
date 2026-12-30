//! Filterbank files and time series of SIGPROC.

use bolide_base::{DType, Result, Source};

use crate::header::{Header, Moment, Reader, Value, damaged, unsupported, up_to};
use crate::layout::{Blocks, Last, Layout, Levels, even_frequencies};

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
            "telescope_id" | "machine_id" | "data_type" | "barycentric" | "pulsarcentric" | "nbits" | "nsamples"
            | "nchans" | "nifs" | "nbeams" | "ibeam" | "nbins" => Value::Int(reader.int()?),
            "npuls" => Value::Int(i64::from_le_bytes(reader.take()?)),
            "signed" => Value::Int(i8::from_le_bytes(reader.take()?).into()),
            "az_start" | "za_start" | "src_raj" | "src_dej" | "tstart" | "tsamp" | "fch1" | "foff" | "refdm"
            | "period" => Value::Float(reader.float()?),
            "rawdatafile" | "source_name" => Value::Text(reader.text()?),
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
    if frequencies.is_empty()
        && let (Some(first), Some(step)) = (header.float("fch1"), header.float("foff"))
    {
        frequencies = even_frequencies(first, step, channels, file);
    }
    Ok(Layout {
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
