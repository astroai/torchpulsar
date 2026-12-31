//! Opens files, and reads them again if another program writes to them meanwhile.

use std::hash::Hash;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::Once;
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, Source, files};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Origin};
use torchhdf5::Dataset;

use crate::formats::hdf5;
use crate::header::up_to;
use crate::layout::{Frequencies, Layout};
use crate::read::Open;

/// What is in a file: its layout, and its numbers if it is HDF5.
type Contents = (Arc<Layout>, Option<Dataset>);

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts {
    contents: Once<Contents>,
}

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.contents.get().map_or(0, |(layout, _)| match &layout.frequencies {
            Frequencies::Listed(all) => 8 * all.len(),
            _ => 0,
        })
    }
}

/// Look what a file is. `hdf5` opens it for the library that knows HDF5.
fn look(file: &dyn Source, hdf5: impl FnOnce() -> Result<Arc<torchhdf5::File>>) -> Result<Contents> {
    let head = up_to(file, 0, 4096)?;
    if hdf5::is_one(&head) {
        let (layout, data) = hdf5::open(&hdf5()?)?;
        return Ok((Arc::new(layout), Some(data)));
    }
    Ok((Arc::new(Layout::of(file, &head)?), None))
}

/// A file, wherever it is.
pub struct File(Place);

enum Place {
    /// Each request looks at the file that is there now.
    Path(PathBuf),
    /// Bytes in memory, or a file on a server, which stay as they are.
    Kept(Open),
}

impl File {
    /// A file on a disk. This opens nothing yet.
    pub fn at(path: impl Into<PathBuf>) -> File {
        File(Place::Path(path.into()))
    }

    /// Bytes that somebody has, such as [`bolide_base::file::Bytes`].
    pub fn of(origin: impl Origin + 'static, name: &str) -> Result<File> {
        let origin: Arc<dyn Origin> = Arc::new(origin);
        let near = torchhdf5::Place::Near(origin.clone());
        File::kept(origin, near, name)
    }

    fn kept(origin: Arc<dyn Origin>, place: torchhdf5::Place, name: &str) -> Result<File> {
        let hdf5 = || torchhdf5::File::new(place, None, torchhdf5::Options::default());
        let (layout, data) = look(&*origin, hdf5).map_err(|error| error.at(name))?;
        Ok(File(Place::Kept(Open { origin, layout, data, name: name.into() })))
    }

    /// A file on a server.
    pub fn from_store(store: Arc<dyn Store>, name: &str) -> Result<File> {
        let file = Arc::new(FarFile::open(store).map_err(|error| error.at(name))?);
        // `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
        File::kept(Arc::new(Timed(file.clone())), torchhdf5::Place::Far(file), name)
    }

    /// Make something of the file, and again if another program writes to it meanwhile.
    pub fn with<T: Hash>(&self, work: impl Fn(&Open) -> Result<T>) -> Result<T> {
        with_all(&[self], |files| work(&files[0]))
    }

    /// What errors call it.
    pub fn name(&self) -> Arc<str> {
        match &self.0 {
            Place::Path(path) => path.display().to_string().into(),
            Place::Kept(open) => open.name.clone(),
        }
    }
}

/// Make something of several files, and again if another program writes to one of them meanwhile. All of them are open
/// at the same time, and a process can have only some hundred.
pub fn with_all<T: Hash>(files: &[&File], mut work: impl FnMut(&[Open]) -> Result<T>) -> Result<T> {
    steady(|| {
        let mut on_disk = vec![];
        let mut open = || {
            let mut opened = Vec::with_capacity(files.len());
            for file in files {
                let path = match &file.0 {
                    Place::Kept(open) => {
                        opened.push(open.clone());
                        continue;
                    }
                    Place::Path(path) => path,
                };
                let name = file.name();
                // If somebody has read this file before, it is still open, and its header is known.
                let file = files::open(path).map_err(|error| at(error, &name))?;
                on_disk.push((file.clone(), name.clone()));
                let known = file.known::<Facts>();
                let origin: Arc<dyn Origin> = Arc::new(Disk::from(file.clone()));
                // This one is open twice, because what is known about a file cannot have the file itself.
                let hdf5 = || torchhdf5::File::open(path, torchhdf5::Options::default());
                let contents = known.contents.get_or_try_init(|| look(&*origin, hdf5));
                let (layout, data) = contents.map_err(|error| at(error, &name))?.clone();
                opened.push(Open { origin, layout, data, name });
            }
            Ok::<_, Error>(opened)
        };
        let opened = open();
        let made = opened.and_then(|opened| work(&opened));
        // This comes last, and also after an error, because half of a new file looks like a damaged one.
        for (file, name) in on_disk {
            file.check().map_err(|error| at(error, &name))?;
        }
        made
    })
}

/// What somebody has asked for in the wrong way is not a matter of the file.
pub fn at(error: Error, name: &str) -> Error {
    match error {
        Error::Missing(_) | Error::Forbidden(_) | Error::Argument(_) => error,
        error => error.at(name),
    }
}
