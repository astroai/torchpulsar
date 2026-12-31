//! Voltages in raw files of GUPPI, as its successors and the recorders of Breakthrough Listen write them too. A file has
//! blocks, each with a header of cards, and in most of them each channel has all its samples one behind the other.

use bolide_base::{DType, Result, Source};

use crate::header::{Header, Moment, Value, card, card_of, damaged, joined, unsupported, up_to};
use crate::layout::{Blocks, Format, Frequencies, Last, Layout, Levels, Place};
use crate::write::New;

const CARD: usize = 80;
/// About as long as a header is, and the longest one.
const USUAL: u64 = 1 << 14;
const LONGEST: u64 = 1 << 20;
/// Where headers begin if the file was written past the cache of the system.
const SECTOR: u64 = 512;
/// The voltages for the codes 0 to 3, in units of the usual step between the levels.
const TWO_BITS: [f32; 4] = [3.335_875, 1.0, -1.0, -3.335_875];

pub fn is_one(head: &[u8]) -> bool {
    let is_card = |card: &[u8; CARD]| card[8] == b'=' && card.iter().all(|byte| matches!(byte, b' '..=b'~'));
    let (cards, _) = head.as_chunks::<CARD>();
    cards.len() > 1 && cards.iter().take(2).all(is_card)
}

/// A header, the first byte behind it, and that behind the numbers that follow.
struct Block {
    header: Header,
    at: u64,
    end: u64,
}

/// The block that begins with this byte. None if the file ends before it does.
fn block(file: &dyn Source, start: u64) -> Result<Option<Block>> {
    let mut header = Header::default();
    let mut size = USUAL;
    let len = loop {
        let bytes = up_to(file, start, size)?;
        header.0.clear();
        let mut cards = bytes.as_chunks::<CARD>().0.iter().map(card);
        let mut count = 0;
        let is_whole = loop {
            count += 1;
            match cards.next() {
                Some((name, _)) if name == "END" => break true,
                Some((name, Some(value))) => header.0.push((name, value)),
                Some(_) => (),
                None => break false,
            }
        };
        if is_whole {
            break count * CARD as u64;
        }
        if start + size >= file.size() {
            return Ok(None);
        }
        if size >= LONGEST {
            return damaged("a header has no end");
        }
        size *= 4;
    };
    let is_direct = header.int("DIRECTIO").is_some_and(|direct| direct != 0);
    let at = start + if is_direct { len.next_multiple_of(SECTOR) } else { len };
    let end = at.checked_add(header.count("BLOCSIZE")?);
    let Some(end) = end else { return damaged("a block has an impossible size") };
    Ok((end <= file.size()).then_some(Block { header, at, end }))
}

/// What the header of a block says about its numbers.
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    size: u64,
    bits: u64,
    channels: u64,
    polarizations: u64,
    /// The samples of a block, without those that the next one has again.
    samples: u64,
    overlap: u64,
}

impl Shape {
    fn of(block: &Block) -> Result<Shape> {
        let header = &block.header;
        let size = header.count("BLOCSIZE")?;
        let bits = header.count_or("NBITS", 8)?;
        let channels = header.count("OBSNCHAN")?;
        // Four stands for both parts of two polarizations.
        let polarizations = match header.count("NPOL")? {
            1 => 1,
            2 | 4 => 2,
            other => return unsupported(format!("{other} polarizations in a raw file")),
        };
        let sample = channels.checked_mul(2 * polarizations * bits.min(64)).unwrap_or(0);
        let Some(all) = size.checked_mul(8).and_then(|bits| bits.checked_div(sample)) else {
            return damaged("it has an impossible number of channels");
        };
        if all * sample != size * 8 {
            return damaged("its blocks do not end with a whole sample");
        }
        let overlap = header.count_or("OVERLAP", 0)?;
        if overlap >= all {
            return damaged("its blocks have no samples of their own");
        }
        Ok(Shape { size, bits, channels, polarizations, samples: all - overlap, overlap })
    }

    /// So many packets of the network a block has, without those that the next one has again.
    fn packets(&self, header: &Header) -> Option<u64> {
        let count = |name| header.count(name).ok().filter(|count| *count > 0);
        count("PIPERBLK").or_else(|| {
            let packet = u128::from(count("PKTSIZE")?);
            let size = u128::from(self.size);
            // Breakthrough Listen packs 8 bits into 2 later on, and the packets are those of before. NPKT has all that
            // came for a block. It is not exact in the files of all recorders, but tells which of the two it was.
            let more = u128::from(8 / self.bits.clamp(1, 8));
            let came = count("NPKT").map_or(size, |count| u128::from(count) * packet);
            let times = if came * 2 > size * (1 + more) { more } else { 1 };
            let bytes = size * times * u128::from(self.samples) / u128::from(self.samples + self.overlap);
            u64::try_from(bytes / packet).ok().filter(|packets| *packets > 0)
        })
    }
}

/// Where the samples of all blocks are.
fn blocks(file: &dyn Source, first: &Block, shape: Shape) -> Result<(Blocks, u64)> {
    let apart = first.end;
    let count = file.size() / apart;
    let packets = shape.packets(&first.header);
    let number = |block: &Block| block.header.count("PKTIDX").ok();
    // The sample of the file that a block begins with, if its number of packets fits to one.
    let start = |block: &Block| {
        let before = u128::from(number(block)?.checked_sub(number(first)?)?) * u128::from(shape.samples);
        let packets = u128::from(packets?);
        if before.is_multiple_of(packets) { u64::try_from(before / packets).ok() } else { None }
    };
    let same = |block: &Block| {
        if Shape::of(block)? == shape { Ok(()) } else { unsupported("the blocks of this file have different shapes") }
    };
    // Nearly all files have blocks of the same size, and none is missing. The last one shows it.
    let is_even = |i: u64| -> Result<bool> {
        let Ok(Some(block)) = block(file, i * apart) else { return Ok(false) };
        same(&block)?;
        Ok(block.end == (i + 1) * apart && start(&block) == Some(i * shape.samples))
    };
    if count > 1 && is_even(1)? && is_even(count - 1)? {
        let blocks = Blocks::Even { at: first.at, apart, samples: shape.samples, count };
        return Ok((blocks, count * shape.samples + shape.overlap));
    }
    let mut found = vec![Place { start: 0, count: shape.samples, at: first.at }];
    let (mut at, mut next) = (first.end, shape.samples);
    // Some programs write no packets, or always the same one. Then all blocks follow each other.
    let mut has_packets = true;
    while let Some(block) = block(file, at)? {
        same(&block)?;
        if found.len() == 1 {
            has_packets = packets.is_some() && number(&block).is_some() && number(&block) != number(first);
        }
        let start = if has_packets { start(&block) } else { Some(next) };
        let Some(start) = start.filter(|start| *start >= next && *start < 1 << 62) else {
            return damaged("the numbers of its packets do not fit to its blocks");
        };
        if let Some(last) = found.last_mut() {
            // If the next block is not there, this one still has the first samples of it.
            last.count += shape.overlap.min(start - next);
        }
        found.push(Place { start, count: shape.samples, at: block.at });
        (at, next) = (block.end, start + shape.samples);
    }
    let last = found.last_mut().expect("the first one is there");
    last.count += shape.overlap;
    let samples = last.start + last.count;
    Ok((Blocks::Listed(found), samples))
}

pub fn layout(file: &dyn Source) -> Result<Layout> {
    let Some(first) = block(file, 0)? else {
        // A recorder that was stopped at once.
        return damaged("it ends within its first block");
    };
    let shape = Shape::of(&first)?;
    let (blocks, samples) = blocks(file, &first, shape)?;
    let Shape { bits, channels, polarizations, .. } = shape;
    let (dtype, levels) = match bits {
        2 => (DType::UInt8, Levels::Table(TWO_BITS.to_vec())),
        4 | 8 => (DType::Int8, Levels::Same),
        16 => (DType::Int16, Levels::Same),
        _ => return unsupported(format!("numbers of {bits} bits in a raw file")),
    };
    let header = first.header;
    let all = shape.samples + shape.overlap;
    // Two kinds of recorders have all channels of a sample together.
    let strides = if header.text("PKTFMT") == Some("SIMPLE") || header.int("CHANMAJ") == Some(1) {
        [2 * polarizations * channels, 2, 2 * polarizations, 1]
    } else {
        [2 * polarizations, 2, 2 * polarizations * all, 1]
    };
    let width = header.float("OBSBW").map(|width| width.abs() * 1e6 / channels as f64);
    let step = header.float("TBIN").or(width.map(|width| 1.0 / width)).filter(|step| *step > 0.0);
    let start = header.int("STT_IMJD").filter(|day| (1..10_000_000).contains(day)).map(|day| {
        let seconds = header.float("STT_SMJD").unwrap_or(0.0) + header.float("STT_OFFS").unwrap_or(0.0);
        // The date is that of the packet 0, in all files of an observation.
        let before = shape.packets(&header).zip(header.count("PKTIDX").ok());
        let before = before.map_or(0.0, |(packets, number)| number as f64 / packets as f64 * shape.samples as f64);
        Moment::of(day, seconds).later(before * step.unwrap_or(0.0))
    });
    // Several antennas have their channels one behind the other.
    let antennas = header.count("NANTS").ok().filter(|count| *count > 1 && channels.is_multiple_of(*count));
    let band = |channels| Frequencies::band(&header, "OBSFREQ", "OBSBW", channels, file);
    let frequencies = match antennas.and_then(|count| usize::try_from(count).ok()) {
        // Together, they are not more than the file has bytes.
        Some(count) if band(channels) != Frequencies::Unknown => {
            Frequencies::listed(band(channels / count as u64).iter().collect::<Vec<_>>().repeat(count))
        }
        Some(_) => Frequencies::Unknown,
        None => band(channels),
    };
    Ok(Layout {
        format: Format::Guppi,
        step,
        start,
        frequencies,
        headers: vec![header],
        shape: [samples, polarizations, channels, 2],
        last: Last::Parts,
        bits,
        dtype,
        // The numbers with 2 bits begin with the lowest ones.
        is_big: bits == 4,
        blocks,
        strides,
        overlap: shape.overlap,
        table: None,
        levels,
    })
}

/// The header in front of a new block.
pub fn header_for(new: &New, block: u64) -> Result<Vec<u8>> {
    const OWN: [&str; 18] = [
        "BLOCSIZE", "NBITS", "NPOL", "OBSNCHAN", "OBSFREQ", "OBSBW", "CHAN_BW", "TBIN", "OVERLAP", "PKTIDX", "PKTSIZE",
        "NPKT", "PIPERBLK", "DIRECTIO", "PKTFMT", "CHANMAJ", "STT_IMJD", "STT_SMJD",
    ];
    let int = |number: u64| Value::Int(number as i64);
    let mut own = vec![
        ("BACKEND", Value::Text("GUPPI".into())),
        ("BLOCSIZE", int(new.bytes(new.block))),
        // Two polarizations with two parts each are four here.
        ("NPOL", int(if new.polarizations == 2 { 4 } else { new.polarizations })),
        ("NBITS", int(new.bits)),
        ("OBSNCHAN", int(new.channels)),
        ("TBIN", Value::Float(new.step)),
        ("OVERLAP", int(0)),
        // As if each block came in a single packet.
        ("PKTSIZE", int(new.bytes(new.block))),
        ("PKTIDX", int(block)),
        ("PKTFMT", Value::Text("1SFA".into())),
        ("DIRECTIO", int(0)),
    ];
    if let Some((middle, width)) = new.middle()? {
        let channel = Value::Float(width / new.channels as f64);
        own.extend([("OBSFREQ", Value::Float(middle)), ("OBSBW", Value::Float(width)), ("CHAN_BW", channel)]);
    }
    if let Some(start) = new.start {
        own.extend([
            ("STT_IMJD", Value::Int(start.day)),
            ("STT_SMJD", Value::Int(start.seconds as i64)),
            ("STT_OFFS", Value::Float(start.seconds.fract())),
        ]);
    }
    let is_own = |name: &str| OWN.contains(&name) || name == "STT_OFFS";
    let mut header = vec![];
    for (name, value) in joined(own, &new.headers[0], is_own) {
        header.extend(card_of(&name, &value)?);
    }
    header.extend(b"END".iter().chain(&[b' '; CARD - 3]));
    Ok(header)
}
