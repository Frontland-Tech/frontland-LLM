use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::{Array, DType, Error, Result, Value};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;

/// A tensor's directory entry.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    /// Fastest-varying dimension first, as GGUF stores them: `dims[0]` is the row length.
    pub dims: Vec<u64>,
    pub dtype: DType,
    /// Bytes from the start of the data section.
    pub offset: u64,
    pub n_bytes: u64,
}

impl Tensor {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// One open GGUF file. Every tensor range is checked on open, so `data` cannot go out of bounds.
pub struct Gguf {
    path: PathBuf,
    version: u32,
    metadata: Vec<(String, Value)>,
    keys: HashMap<String, usize>,
    tensors: Vec<Tensor>,
    names: HashMap<String, usize>,
    data_start: u64,
    map: Mmap,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::open_inner(path).map_err(|e| e.at(path))
    }

    fn open_inner(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::new(e.to_string()))?;
        // SAFETY: the map is read-only and private to this process. Another program truncating the
        // file while it is open would fault; model files are not modified in place.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| Error::new(format!("cannot map: {e}")))?;

        let mut c = Cursor { bytes: &map, pos: 0 };
        if c.take(4)? != MAGIC {
            return Err(Error::new("not a GGUF file"));
        }
        let version = c.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(Error::new(format!("GGUF version {version} is not supported (2 and 3 are)")));
        }
        let n_tensors = c.u64()?;
        let n_metadata = c.u64()?;

        let mut metadata = Vec::new();
        let mut keys = HashMap::new();
        for _ in 0..n_metadata {
            let key = c.string()?;
            let kind = c.u32()?;
            let value = c.value(kind).map_err(|e| Error::new(format!("metadata {key}: {e}")))?;
            if keys.insert(key.clone(), metadata.len()).is_some() {
                return Err(Error::new(format!("metadata {key} appears twice")));
            }
            metadata.push((key, value));
        }

        let alignment = match keys.get("general.alignment") {
            Some(&i) => metadata[i].1.as_u64().unwrap_or(0),
            None => DEFAULT_ALIGNMENT,
        };
        if !alignment.is_power_of_two() {
            return Err(Error::new("general.alignment is not a power of two"));
        }

        let mut tensors = Vec::new();
        let mut names = HashMap::new();
        for _ in 0..n_tensors {
            let t = c.tensor(alignment)?;
            if names.insert(t.name.clone(), tensors.len()).is_some() {
                return Err(Error::new(format!("tensor {} appears twice", t.name)));
            }
            tensors.push(t);
        }

        let data_start = (c.pos as u64).next_multiple_of(alignment);
        for t in &tensors {
            let end = data_start.checked_add(t.offset).and_then(|x| x.checked_add(t.n_bytes));
            if end.is_none_or(|end| end > map.len() as u64) {
                return Err(Error::new(format!(
                    "tensor {} runs past the end of the file; the download is probably incomplete",
                    t.name
                )));
            }
        }

        Ok(Self { path: path.to_path_buf(), version, metadata, keys, tensors, names, data_start, map })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn file_bytes(&self) -> u64 {
        self.map.len() as u64
    }

    /// All metadata, in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.keys.get(key).map(|&i| &self.metadata[i].1)
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.names.get(name).map(|&i| &self.tensors[i])
    }

    /// The stored bytes of a tensor of this file, by name.
    pub fn data(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensor(name)?;
        let start = (self.data_start + t.offset) as usize;
        Some(&self.map[start..start + t.n_bytes as usize])
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .bytes
            .get(self.pos..)
            .and_then(|rest| rest.get(..n))
            .ok_or_else(|| Error::new(format!("the header ends early, at byte {}", self.pos)))?;
        self.pos += n;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("take returned N bytes"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        let bytes = self.take(usize::try_from(n).unwrap_or(usize::MAX))?;
        String::from_utf8(bytes.to_vec()).map_err(|_| Error::new(format!("invalid UTF-8 before byte {}", self.pos)))
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => Value::Uint(self.array::<1>()?[0] as u64),
            1 => Value::Int(self.array::<1>()?[0] as i8 as i64),
            2 => Value::Uint(u16::from_le_bytes(self.array()?) as u64),
            3 => Value::Int(i16::from_le_bytes(self.array()?) as i64),
            4 => Value::Uint(self.u32()? as u64),
            5 => Value::Int(i32::from_le_bytes(self.array()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.array()?) as f64),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => Value::Array(self.array_value()?),
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            _ => return Err(Error::new(format!("unknown value type {kind}"))),
        })
    }

    fn array_value(&mut self) -> Result<Array> {
        let kind = self.u32()?;
        let n = self.u64()?;
        // Collecting from an iterator over fallible reads: a false length fails at the end of the
        // file instead of reserving memory for it.
        macro_rules! collect {
            ($variant:ident, $pattern:pat => $out:expr) => {
                Array::$variant(
                    (0..n)
                        .map(|_| match self.value(kind)? {
                            $pattern => Ok($out),
                            _ => unreachable!("the element type is fixed by `kind`"),
                        })
                        .collect::<Result<Vec<_>>>()?,
                )
            };
        }
        Ok(match kind {
            0 | 2 | 4 | 10 => collect!(Uint, Value::Uint(v) => v),
            1 | 3 | 5 | 11 => collect!(Int, Value::Int(v) => v),
            6 | 12 => collect!(Float, Value::Float(v) => v),
            7 => collect!(Bool, Value::Bool(v) => v),
            8 => collect!(Str, Value::Str(v) => v),
            _ => return Err(Error::new(format!("arrays of value type {kind} are not supported"))),
        })
    }

    fn tensor(&mut self, alignment: u64) -> Result<Tensor> {
        let name = self.string()?;
        let bad = |why: String| Error::new(format!("tensor {name}: {why}"));
        let n_dims = self.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(bad(format!("{n_dims} dimensions")));
        }
        let dims = (0..n_dims).map(|_| self.u64()).collect::<Result<Vec<_>>>()?;
        let id = self.u32()?;
        let dtype = DType::from_id(id).ok_or_else(|| bad(format!("tensor type {id} is not supported")))?;
        let offset = self.u64()?;
        if offset % alignment != 0 {
            return Err(bad(format!("offset {offset} is not aligned")));
        }
        if dims[0] % dtype.block_len() != 0 {
            return Err(bad(format!("a row of {} is not whole {dtype} blocks", dims[0])));
        }
        let n_bytes = dims
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .and_then(|n| (n / dtype.block_len()).checked_mul(dtype.block_bytes()))
            .ok_or_else(|| bad("size overflows".into()))?;
        Ok(Tensor { name, dims, dtype, offset, n_bytes })
    }
}
