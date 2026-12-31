//! Time series of PRESTO: a file `.dat` with floats alone, and a file `.inf` beside it, whose lines say what they are.

use std::path::Path;

use bolide_base::{DType, Error, Result, Source};

use crate::header::{DAY, Header, Moment, Value, float, joined, number, unsupported};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels};
use crate::write::New;

/// How a line begins, the name of its value in the programs of PRESTO itself, and whether that is a text.
const LINES: [(&str, &str, bool); 21] = [
    ("Data file name without suffix          ", "basenm", true),
    ("Telescope used                         ", "telescope", true),
    ("Instrument used                        ", "instrument", true),
    ("Object being observed                  ", "object", true),
    ("J2000 Right Ascension (hh:mm:ss.ssss)  ", "RA", true),
    ("J2000 Declination     (dd:mm:ss.ssss)  ", "DEC", true),
    ("Data observed by                       ", "observer", true),
    ("Epoch of observation (MJD)             ", "epoch", false),
    ("Barycentered?           (1 yes, 0 no)  ", "bary", false),
    ("Number of bins in the time series      ", "N", false),
    ("Width of each time series bin (sec)    ", "dt", false),
    ("Any breaks in the data? (1 yes, 0 no)  ", "breaks", false),
    ("On/Off bin pair", "onoff", true),
    ("Type of observation (EM band)          ", "waveband", true),
    ("Beam diameter (arcsec)                 ", "beam_diam", false),
    ("Dispersion measure (cm-3 pc)           ", "DM", false),
    ("Central freq of low channel (MHz)      ", "lofreq", false),
    ("Total bandwidth (MHz)                  ", "BW", false),
    ("Number of channels                     ", "numchan", false),
    ("Channel bandwidth (MHz)                ", "chan_width", false),
    ("Data analyzed by                       ", "analyzer", true),
];
const NOTES: &str = "Any additional notes";
/// The names of what follows from the numbers, and of the ranges that would not be true for other ones.
const OWN: [&str; 7] = ["basenm", "epoch", "N", "dt", "breaks", "onoff", "notes"];

/// Those about the channels that were added up.
const BAND: [&str; 4] = ["lofreq", "BW", "numchan", "chan_width"];

/// The words of a line that all programs write in the same way, whatever is in brackets.
fn words(line: &str) -> &str {
    line.split(['(', '?']).next().unwrap_or_default().trim()
}

/// What a file `.inf` says.
#[derive(Debug, PartialEq)]
pub struct Series {
    header: Header,
    start: Option<Moment>,
}

/// The values of a file `.inf`, or None if it is something else.
pub fn series_of(text: &str) -> Option<Series> {
    let mut header = Header::default();
    let mut start = None;
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim_start().starts_with(NOTES) {
            let notes = lines.map(str::trim).filter(|line| !line.is_empty()).collect::<Vec<_>>().join("\n");
            header.0.push(("notes".into(), Value::Text(notes)));
            break;
        }
        // Some have a sign in what comes before the value as well.
        let Some((before, value)) = line.rsplit_once('=') else { continue };
        let is_line = |(begin, ..): &&(&str, &str, bool)| before.trim_start().starts_with(words(begin));
        let Some((_, name, is_text)) = LINES.iter().find(is_line) else { continue };
        let value = value.trim();
        if *name == "epoch" {
            start = moment_of(value);
        }
        if let ("onoff", Some((_, Value::Text(all)))) = (*name, header.0.iter_mut().find(|(known, _)| known == name)) {
            all.push_str("; ");
            all.push_str(value);
            continue;
        }
        let value = number(value).filter(|_| !is_text).unwrap_or_else(|| Value::Text(value.into()));
        header.0.push(((*name).into(), value));
    }
    (header.get("dt").is_some() && header.get("N").is_some()).then_some(Series { header, start })
}

/// A date whose digits behind the point are more than a single number can have.
fn moment_of(text: &str) -> Option<Moment> {
    let (day, part) = text.split_once('.').unwrap_or((text, "0"));
    if !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (day, fraction): (i64, f64) = (day.trim().parse().ok()?, format!("0.{part}").parse().ok()?);
    let error = 0.5 * 0.1f64.powi(part.len().min(300) as i32) * DAY;
    (1..10_000_000).contains(&day).then(|| Moment { error, ..Moment::of(day, fraction * DAY) })
}

/// The middle of all channels that were added up, and their width together.
fn band_of(header: &Header) -> Option<(f64, f64)> {
    let (low, width) = (header.float("lofreq")?, header.float("chan_width")?);
    let count = header.float("numchan").unwrap_or(1.0).max(1.0);
    (low > 0.0).then_some((low + (count - 1.0) / 2.0 * width, count * width))
}

/// Of the file with the numbers, which has nothing else.
pub fn layout(file: &dyn Source, series: &Series) -> Result<Layout> {
    let Series { header, start } = series;
    let samples = file.size() / 4;
    Ok(Layout {
        format: Format::Presto,
        step: header.float("dt"),
        start: *start,
        frequencies: band_of(header).map_or(Frequencies::Unknown, |(first, step)| Frequencies::Even {
            first,
            step,
            count: 1,
        }),
        headers: vec![header.clone()],
        shape: [samples, 1, 1, 1],
        last: Last::Nothing,
        bits: 32,
        dtype: DType::Float32,
        is_big: false,
        blocks: Blocks::Even { at: 0, apart: 0, samples, count: 1 },
        strides: [1; 4],
        overlap: 0,
        table: None,
        levels: Levels::Same,
    })
}

/// The lines for a new file with so many samples.
pub fn header_for(new: &New, path: &Path, samples: u64) -> Result<Vec<u8>> {
    let text = |text: &str| Value::Text(text.into());
    let name = path.file_stem().map(|name| name.to_string_lossy()).unwrap_or_default();
    let mut own = vec![
        ("basenm", text(&name)),
        ("telescope", text("Unknown")),
        ("instrument", text("Unknown")),
        ("object", text("Unknown")),
        ("RA", text("00:00:00.0000")),
        ("DEC", text("00:00:00.0000")),
        ("observer", text("Unknown")),
        ("bary", Value::Int(0)),
        ("N", Value::Int(samples as i64)),
        ("dt", Value::Float(new.step)),
        ("breaks", Value::Int(0)),
        ("waveband", text("Radio")),
        ("beam_diam", Value::Int(0)),
        ("DM", Value::Float(0.0)),
        ("lofreq", Value::Float(0.0)),
        ("BW", Value::Float(0.0)),
        ("numchan", Value::Int(1)),
        ("chan_width", Value::Float(0.0)),
        ("analyzer", text("torchpulsar")),
    ];
    // The channels that were added up, and this one begins with the lowest. Another file of PRESTO still has them.
    let band = new.band()?;
    let has_band = band_of(&Header(new.headers[0].clone())).is_some_and(|(middle, _)| {
        matches!(band, Some((first, _)) if new.frequencies.count() == Some(1) && (first - middle).abs() < 1e-9 * middle)
    });
    if let Some((first, step)) = band {
        let count = new.frequencies.count().unwrap_or(1);
        let last = first + step * (count - 1) as f64;
        for (name, value) in own.iter_mut() {
            match *name {
                "lofreq" => *value = Value::Float(first.min(last)),
                "BW" => *value = Value::Float(step.abs() * count as f64),
                "numchan" => *value = Value::Int(count as i64),
                "chan_width" => *value = Value::Float(step.abs()),
                _ => (),
            }
        }
    }
    let is_own = |name: &str| OWN.contains(&name) || (!has_band && band.is_some() && BAND.contains(&name));
    let all = joined(own, &new.headers[0], is_own);
    let mut lines = String::new();
    for (begin, name, _) in LINES {
        let value = all.iter().find(|(known, _)| known == name).map(|(_, value)| value);
        let value = match (name, value) {
            ("onoff", _) => continue,
            ("epoch", _) => {
                let start = new.start.unwrap_or(Moment { day: 0, seconds: 0.0, error: 0.0 });
                // As many digits as PRESTO writes itself.
                let part = (start.seconds / DAY * 1e15) as u64;
                format!("{:05}.{:015}", start.day, part.min(999_999_999_999_999))
            }
            (_, Some(Value::Text(text))) if text.contains(['\n', '=']) => return refused(name),
            (_, Some(Value::Text(text))) => text.clone(),
            (_, Some(Value::Int(number))) => number.to_string(),
            (_, Some(Value::Float(number))) if number.is_finite() => float(*number),
            _ => return refused(name),
        };
        lines.push_str(&format!(" {begin}=  {value}\n"));
    }
    lines.push_str(&format!(" {NOTES}:\n"));
    if let Some((_, Value::Text(notes))) = new.headers[0].iter().find(|(name, _)| name == "notes") {
        notes.lines().for_each(|note| lines.push_str(&format!("    {note}\n")));
    }
    for (name, _) in &new.headers[0] {
        if name != "notes" && !LINES.iter().any(|(_, known, _)| known == name) {
            return refused(name);
        }
    }
    Ok(lines.into_bytes())
}

fn refused<T>(name: &str) -> Result<T> {
    Err(Error::Argument(format!("the header of PRESTO has no name {name:?} for such a value")))
}

/// Only a series of numbers has a place there.
pub fn check(new: &New) -> Result<()> {
    if new.polarizations * new.channels * new.parts != 1 {
        return unsupported("PRESTO has a time series of a single channel in a file. Write each of them alone");
    }
    header_for(new, Path::new("a"), 0).map(|_| ())
}

/// What a header of SIGPROC says in the other names.
pub fn from_sigproc(header: &Header) -> Vec<(String, Value)> {
    let mut all = vec![];
    if let Some(name) = header.text("source_name") {
        all.push(("object".into(), Value::Text(name.into())));
    }
    if let Some(value) = header.int("barycentric") {
        all.push(("bary".into(), Value::Int(value)));
    }
    if let Some(value) = header.float("refdm") {
        all.push(("DM".into(), Value::Float(value)));
    }
    // 123456.7 stands for 12:34:56.7.
    for (from, to) in [("src_raj", "RA"), ("src_dej", "DEC")] {
        if let Some(value) = header.float(from).filter(|value| value.abs() < 1e7) {
            let tenths = (value.abs() * 1e4).round() as u64;
            let (whole, rest) = (tenths / 10_000, tenths % 10_000);
            let sign = if value < 0.0 { "-" } else { "" };
            let (hours, minutes, seconds) = (whole / 10_000, whole / 100 % 100, whole % 100);
            all.push((to.into(), Value::Text(format!("{sign}{hours:02}:{minutes:02}:{seconds:02}.{rest:04}"))));
        }
    }
    all
}
