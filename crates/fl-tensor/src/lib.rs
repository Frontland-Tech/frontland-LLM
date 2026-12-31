//! Weights as they are stored in a model file, and the arithmetic on them.
//!
//! Everything here is computed in `f32` from the decoded weights, in an order that depends neither on the
//! processor nor on how many inputs are given at once. So the same model and tokens give the same bits
//! everywhere, and faster kernels have something exact to be compared with.

mod decode;
mod grids;
mod matrix;
mod simd;

pub use decode::{can_decode, decode};
pub use matrix::Matrix;
pub use simd::{delta_step, dot};
