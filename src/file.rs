//! Opens files, and reads them again if another program writes to them meanwhile.

use std::hash::Hash;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::Once;
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, files};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Origin};

use crate::layout::Layout;
use crate::read::Open;

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts {
    layout: Once<Arc<Layout>>,
}

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.layout.get().map_or(0, |layout| 8 * layout.frequencies.len())
    }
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
        let layout = Arc::new(Layout::of(&*origin).map_err(|error| error.at(name))?);
        Ok(File(Place::Kept(Open { origin, layout, name: name.into() })))
    }

    /// A file on a server.
    pub fn from_store(store: Arc<dyn Store>, name: &str) -> Result<File> {
        // `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
        File::of(Timed(FarFile::open(store).map_err(|error| error.at(name))?), name)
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
                let layout = known.layout.get_or_try_init(|| Layout::of(&*origin).map(Arc::new));
                let layout = layout.map_err(|error| at(error, &name))?.clone();
                opened.push(Open { origin, layout, name });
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
