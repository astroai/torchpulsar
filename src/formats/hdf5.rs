//! Filterbank files of Breakthrough Listen, which are HDF5: a dataset `data` with the axes time, polarization and
//! channel, whose attributes have the names of SIGPROC.

use std::sync::Arc;

use bolide_base::{Array, DType, Error, Result};
use torchhdf5::{Ask, Axis, Codec, Data, Dataset, File, Item, Object, Packing, Part, Request, Split, Values, Writer};

use crate::formats::sigproc;
use crate::header::{Header, Moment, Value, damaged, joined, unsupported};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels};
use crate::read;
use crate::write::New;

const SIGNATURE: &[u8] = b"\x89HDF\r\n\x1a\n";
/// The dataset with the numbers.
const DATA: &str = "data";
/// Bitshuffle, and what its files say about the size of its blocks and about LZ4 behind it.
const BITSHUFFLE: u16 = 32008;
const USUAL_WITH_LZ4: [u32; 2] = [0, 2];
/// A chunk of a new file has no more channels, and about so many bytes before they are packed.
const TOGETHER: u64 = 1 << 16;
const CHUNK: u64 = 1 << 20;

/// Something else can be in front of HDF5.
pub fn is_one(head: &[u8]) -> bool {
    [0, 512, 1024, 2048].iter().any(|at| head.get(*at..).is_some_and(|head| head.starts_with(SIGNATURE)))
}

/// A value of an attribute, if it is a single one.
fn value_of(parts: &[Part]) -> Option<Value> {
    let [Part { names, values, .. }] = parts else { return None };
    match values {
        _ if !names.is_empty() => None,
        Values::Texts(texts) if texts.len() == 1 => {
            Some(Value::Text(String::from_utf8_lossy(texts.get(0)?).trim_end().into()))
        }
        Values::Numbers(array) => number_of(array),
        _ => None,
    }
}

fn number_of(array: &Array) -> Option<Value> {
    fn one<const N: usize>(array: &Array) -> Option<[u8; N]> {
        array.bytes().try_into().ok()
    }
    let int = |number: i64| Some(Value::Int(number));
    match array.dtype() {
        DType::Bool => one(array).map(|[byte]| Value::Bool(byte != 0)),
        DType::UInt8 => int(u8::from_ne_bytes(one(array)?).into()),
        DType::Int8 => int(i8::from_ne_bytes(one(array)?).into()),
        DType::UInt16 => int(u16::from_ne_bytes(one(array)?).into()),
        DType::Int16 => int(i16::from_ne_bytes(one(array)?).into()),
        DType::UInt32 => int(u32::from_ne_bytes(one(array)?).into()),
        DType::Int32 => int(i32::from_ne_bytes(one(array)?).into()),
        DType::UInt64 => int(u64::from_ne_bytes(one(array)?).try_into().ok()?),
        DType::Int64 => int(i64::from_ne_bytes(one(array)?)),
        DType::Float32 => Some(Value::Float(f32::from_ne_bytes(one(array)?).into())),
        DType::Float64 => Some(Value::Float(f64::from_ne_bytes(one(array)?))),
        _ => None,
    }
}

/// The numbers of a file, and what it says about them.
pub fn open(file: &Arc<File>) -> Result<(Layout, Dataset)> {
    let root = file.root();
    let class = root.attributes().get("CLASS")?.and_then(|parts| value_of(&parts));
    if class != Some(Value::Text("FILTERBANK".into())) {
        return unsupported(
            "this file of HDF5 is no filterbank of Breakthrough Listen, which has a CLASS of FILTERBANK. torchhdf5 reads \
             any file of HDF5",
        );
    }
    let Some(Object::Dataset(data)) = root.get(DATA)? else {
        return damaged(format!("it has no dataset {DATA:?}"));
    };
    let (&[samples, polarizations, channels], [column]) = (data.about.shape(), &data.about.columns[..]) else {
        return damaged(format!("the dataset {DATA:?} has other axes than time, polarization and channel"));
    };
    let dtype = match &column.item {
        Item::Number(_) if column.names.is_empty() && column.count() == 1 => column.dtype()?,
        _ => return unsupported("the samples of this file are no plain numbers"),
    };
    if matches!(dtype, DType::Bool | DType::Complex64 | DType::Complex128) {
        return unsupported(format!("samples of the type {}", dtype.name()));
    }
    let Some(sample) = polarizations.checked_mul(channels).filter(|count| (1..1 << 40).contains(count)) else {
        return damaged("it has an impossible number of channels");
    };
    let attributes = data.attributes().load()?;
    let header = Header(attributes.iter().filter_map(|(name, parts)| Some((name.clone(), value_of(parts)?))).collect());
    let frequencies = match (header.float("fch1"), header.float("foff")) {
        (Some(first), Some(step)) => Frequencies::Even { first, step, count: channels },
        _ => Frequencies::Unknown,
    };
    let layout = Layout {
        format: Format::Hdf5,
        step: header.float("tsamp"),
        start: header.float("tstart").and_then(Moment::of_date),
        headers: vec![header],
        shape: [samples, polarizations, channels, 1],
        last: Last::Nothing,
        bits: dtype.size() as u64 * 8,
        dtype,
        is_big: false,
        blocks: Blocks::Chunks { samples: data.about.chunks().map_or(1, |chunk| chunk[0]) },
        strides: [sample, channels, 1, 1],
        overlap: 0,
        table: None,
        levels: Levels::Same,
        frequencies,
    };
    Ok((layout.checked()?, data))
}

/// Read boxes, one behind the other in memory, as numbers of this type.
pub fn read(data: &Dataset, parts: &[read::Part], dtype: DType, out: &mut [u8]) -> Result<()> {
    let range = |axis: &read::Axis| Axis::Range { start: axis.start, step: axis.step, count: axis.count };
    let requests: Vec<_> = parts.iter().map(|part| Request::new(part[..3].iter().map(range).collect())).collect();
    data.load_into(out, &requests, Ask { column: 0, dtype: Some(dtype) }, None)
}

/// The channels that a chunk of a new file has.
fn together(new: &New) -> u64 {
    new.channels.div_ceil(new.channels.div_ceil(TOGETHER))
}

/// How many samples are best in a chunk.
pub fn best_block(new: &New) -> u64 {
    (CHUNK / (together(new) * new.dtype.size() as u64)).max(1)
}

/// Write more samples.
pub fn append(file: &mut Writer, new: &New, numbers: &[u8]) -> Result<()> {
    let row = new.bytes(1) as usize;
    let count = |number: u64| usize::try_from(number).map_err(|_| Error::Argument("a chunk is too large".into()));
    let shape = [numbers.len() / row, count(new.polarizations)?, count(new.channels)?];
    let packing = Packing {
        codec: Some(Codec::Other(BITSHUFFLE, USUAL_WITH_LZ4.into())),
        split: Split::Into(vec![count(new.block)?, 1, count(together(new))?]),
        ..Packing::default()
    };
    file.append(DATA, Data::Numbers(new.dtype, numbers), &shape, &packing)
}

/// Say what the numbers are, and complete the file.
pub fn finish(mut file: Writer, new: &New) -> Result<()> {
    file.attribute("", "CLASS", Data::Texts(&["FILTERBANK"]), &[])?;
    file.attribute("", "VERSION", Data::Texts(&["1.0"]), &[])?;
    file.attribute(DATA, "DIMENSION_LABELS", Data::Texts(&["time", "feed_id", "frequency"]), &[3])?;
    let mut own = sigproc::own(new)?;
    // The type of the numbers has it.
    own.retain(|(name, _)| *name != "signed");
    let is_own = |name: &str| sigproc::OWN.contains(&name) || name == "DIMENSION_LABELS";
    for (name, value) in joined(own, &new.headers[0], is_own) {
        match value {
            Value::Bool(value) => file.attribute(DATA, &name, Data::Numbers(DType::Bool, &[value.into()]), &[]),
            Value::Int(value) => file.attribute(DATA, &name, Data::Numbers(DType::Int64, &value.to_ne_bytes()), &[]),
            Value::Float(value) => {
                file.attribute(DATA, &name, Data::Numbers(DType::Float64, &value.to_ne_bytes()), &[])
            }
            Value::Text(value) => file.attribute(DATA, &name, Data::Texts(&[&value]), &[]),
        }?;
    }
    file.finish()
}

/// The attributes for what a header of SIGPROC says. That one has places in the sky as 123456.7 for 12:34:56.7, and
/// these files have hours and degrees.
pub fn from_sigproc(header: &Header) -> Vec<(String, Value)> {
    let place = |value: &Value| {
        let packed = value.float()?;
        let (minutes, whole) = (packed.abs() % 1e4, (packed.abs() / 1e4).trunc());
        let parts = whole + (minutes / 100.0).trunc() / 60.0 + minutes % 100.0 / 3600.0;
        Some(Value::Float(parts.copysign(packed)))
    };
    with_places(header, place)
}

/// The other way round, with the names that SIGPROC knows.
pub fn to_sigproc(header: &Header) -> Vec<(String, Value)> {
    let place = |value: &Value| {
        let (parts, is_negative) = match value {
            Value::Text(text) => {
                // Such as 12:34:56.7 or 12h34m56.7s.
                let parts = text.split(|letter: char| !letter.is_ascii_digit() && letter != '.');
                let parts = parts.filter_map(|part| part.parse::<f64>().ok()).collect::<Vec<_>>();
                (parts, text.trim_start().starts_with('-'))
            }
            value => (vec![value.float()?.abs()], value.float()? < 0.0),
        };
        let seconds = parts.iter().zip([3600.0, 60.0, 1.0]).map(|(part, unit)| part * unit).sum::<f64>();
        // Otherwise, there would be 60 seconds sometimes.
        let seconds = (seconds * 1e6).round() / 1e6;
        let (whole, minutes) = ((seconds / 3600.0).trunc(), (seconds % 3600.0 / 60.0).trunc());
        let packed = whole * 1e4 + minutes * 100.0 + seconds % 60.0;
        (!parts.is_empty()).then_some(Value::Float(if is_negative { -packed } else { packed }))
    };
    let mut all = with_places(header, place);
    all.retain(|(name, _)| sigproc::knows(name));
    all
}

fn with_places(header: &Header, place: impl Fn(&Value) -> Option<Value>) -> Vec<(String, Value)> {
    let one = |(name, value): &(String, Value)| {
        let is_place = matches!(name.as_str(), "src_raj" | "src_dej");
        Some((name.clone(), if is_place { place(value)? } else { value.clone() }))
    };
    header.0.iter().filter_map(one).collect()
}
