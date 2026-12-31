use std::path::{Path, PathBuf};

use crate::{Error, Gguf, Result, Tensor, Value};

/// A model as one or more GGUF files (`name-00001-of-00003.gguf`, …).
pub struct Model {
    files: Vec<Gguf>,
}

/// A tensor together with the bytes it stores.
#[derive(Clone, Copy)]
pub struct TensorRef<'a> {
    pub info: &'a Tensor,
    pub data: &'a [u8],
}

impl Model {
    /// Opens a model from any one of its files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let files = shard_paths(path.as_ref()).iter().map(Gguf::open).collect::<Result<Vec<_>>>()?;
        for (i, file) in files.iter().enumerate() {
            for t in file.tensors() {
                if files[..i].iter().any(|f| f.tensor(&t.name).is_some()) {
                    return Err(Error::new(format!("tensor {} is in more than one file", t.name)).at(file.path()));
                }
            }
        }
        if let Some(expected) = files[0].get("split.tensors.count").and_then(Value::as_u64) {
            let found: usize = files.iter().map(|f| f.tensors().len()).sum();
            if found as u64 != expected {
                return Err(Error::new(format!("the files hold {found} tensors, not the {expected} announced"))
                    .at(files[0].path()));
            }
        }
        Ok(Self { files })
    }

    pub fn files(&self) -> &[Gguf] {
        &self.files
    }

    /// Model metadata: the first file carries it.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.files[0].get(key)
    }

    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.files.iter().flat_map(|f| f.tensors())
    }

    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        self.files.iter().find_map(|f| Some(TensorRef { info: f.tensor(name)?, data: f.data(name)? }))
    }
}

/// Every file of the split `path` belongs to, or `path` alone.
fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let parts = path.file_name().and_then(|n| n.to_str()).and_then(|name| {
        let stem = name.strip_suffix(".gguf")?;
        let (rest, total) = stem.rsplit_once("-of-")?;
        let (prefix, index) = rest.rsplit_once('-')?;
        let number = |s: &str| (s.len() == 5).then(|| s.parse::<u32>().ok()).flatten();
        let (index, total) = (number(index)?, number(total)?);
        (1..=total).contains(&index).then_some((prefix, total))
    });
    match parts {
        Some((prefix, total)) => {
            (1..=total).map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf"))).collect()
        }
        None => vec![path.to_path_buf()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_names() {
        let names = |p: &str| shard_paths(Path::new(p)).iter().map(|p| p.display().to_string()).collect::<Vec<_>>();
        assert_eq!(names("m/a-00002-of-00002.gguf"), ["m/a-00001-of-00002.gguf", "m/a-00002-of-00002.gguf"]);
        for single in ["a.gguf", "a-1-of-2.gguf", "a-00003-of-00002.gguf", "x-of-y.gguf"] {
            assert_eq!(names(single), [single]);
        }
    }
}
