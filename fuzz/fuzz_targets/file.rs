//! Any bytes are a file, or an error. A window has the same numbers as the whole.
//!
//!     python fuzz/seeds.py fuzz/corpus/file
//!     cargo +nightly fuzz run file -- -max_len=100000 -rss_limit_mb=4000

#![no_main]

use bolide_base::Result;
use bolide_base::file::Bytes;
use libfuzzer_sys::fuzz_target;
use std::sync::Arc;
use torchpulsar::file::File;
use torchpulsar::formats::presto::series_of;
use torchpulsar::layout::{Blocks, Hints, Last};
use torchpulsar::read::{Numbers, Open, Span, column, read};
use torchpulsar::recording::Recording;

/// A window that is larger is not read.
const MOST: usize = 1 << 20;

fn look(open: &Open, seed: u64) -> Result<()> {
    let shape = open.layout.shape;
    for name in ["DAT_WTS", "OFFS_SUB", "DATA", "redchi"] {
        let _ = column(open, name);
    }
    let samples = shape[0].min(200);
    let count = shape[1..].iter().try_fold(samples as usize, |all, len| all.checked_mul(*len as usize));
    if count.is_none_or(|count| count == 0 || count > MOST) {
        return Ok(());
    }
    let mut lens = shape;
    lens[0] = samples;
    let mut whole = lens.map(Span::all);
    let mut random = seed;
    let mut next = |below: u64| {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (random >> 33) % below
    };
    // Most faults would be where one block ends and the next one begins.
    let block = match &open.layout.blocks {
        Blocks::Even { samples, .. } | Blocks::Chunks { samples } => *samples,
        Blocks::Listed(places) => places[0].count,
        Blocks::Frames(frames) => frames.samples,
    };
    let edge = (1 + next(3)).saturating_mul(block).saturating_sub(next(samples));
    whole[0].start = edge.min(shape[0] - samples);
    let mut part = lens.map(|len| {
        let (start, step) = (next(len), 1 + next(3));
        Span { start, count: 1 + next((len - start).div_ceil(step)) as usize, step }
    });
    let mut places = vec![0];
    for (span, len) in part.iter().zip(lens) {
        places = places.iter().flat_map(|place| span.places().map(move |i| place * len + i)).collect();
    }
    part[0].start += whole[0].start;
    for numbers in [Numbers::Raw, Numbers::Scaled { is_weighted: true }] {
        // Complex numbers have both parts.
        let is_complex = open.layout.last == Last::Parts && numbers != Numbers::Raw;
        if is_complex && part[3] != whole[3] {
            continue;
        }
        let shape = |part: &[Span; 4]| {
            let shape = part.map(|span| span.count);
            if is_complex { shape[..3].to_vec() } else { shape.to_vec() }
        };
        let Ok(all) = read(open, &[whole], &shape(&whole), numbers) else { continue };
        let size = numbers.size(&open.layout);
        let wanted = places.iter().flat_map(|&i| &all.bytes()[i as usize * size..][..size]);
        let found = read(open, &[part], &shape(&part), numbers).expect("all of it could be read");
        let wanted: Vec<u8> = wanted.copied().collect();
        assert!(same(found.bytes(), &wanted, numbers), "a part differs from the same places of the whole");
    }
    Ok(())
}

/// Whether the bytes are the same. The sign and the spare bits of a NaN that was calculated depend on the instructions
/// that the compiler chose, so there one NaN is as good as another.
fn same(found: &[u8], wanted: &[u8], numbers: Numbers) -> bool {
    if matches!(numbers, Numbers::Raw) || found.len() != wanted.len() {
        return found == wanted;
    }
    found.chunks_exact(4).zip(wanted.chunks_exact(4)).all(|(found, wanted)| {
        let is_nan = |bytes: &[u8]| f32::from_ne_bytes(bytes.try_into().expect("four bytes")).is_nan();
        found == wanted || (is_nan(found) && is_nan(wanted))
    })
}

fuzz_target!(|bytes: &[u8]| {
    let seed = bytes.iter().fold(1u64, |all, byte| all.wrapping_mul(31).wrapping_add(u64::from(*byte)));
    let bytes = Arc::new(bytes.to_vec());
    let open = |hints| File::of(Bytes(bytes.clone()), "bytes", hints);
    // This is the header of a time series, and also its numbers.
    let series = series_of(&String::from_utf8_lossy(&bytes)).map(Arc::new);
    // A file of Mark 5B does not say how many channels it has.
    let more = Hints { series, channels: Some(1 << (seed % 5)), day: Some(59000.0), ..Hints::default() };
    if let Ok(file) = open(Hints::default()).or_else(|_| open(more)) {
        let _ = file.with(|open| look(open, seed));
        let _ = Recording::open(vec![file], true).and_then(|recording| recording.gaps());
    }
});
