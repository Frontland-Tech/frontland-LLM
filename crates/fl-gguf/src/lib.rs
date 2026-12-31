//! GGUF model files: metadata, tensor directory and zero-copy tensor bytes over a memory map.

mod dtype;
mod error;
mod reader;
mod split;
mod value;
mod writer;

pub use dtype::DType;
pub use error::{Error, Result};
pub use reader::{Gguf, Tensor};
pub use split::{Model, TensorRef};
pub use value::{Array, Value};
pub use writer::Writer;
