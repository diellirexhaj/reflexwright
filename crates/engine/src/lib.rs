//! Signals in, answers out.
//!
//! Everything a small chip has to repeat later is written here with plain arithmetic in a fixed
//! order: the exported C and Rust code does the same steps and gets the same bits.

#![forbid(unsafe_code)]

pub mod anomaly;
pub mod features;
pub mod fft;
pub mod filter;
pub mod listen;
pub mod math;
pub mod net;
pub mod quant;
pub mod rng;
pub mod train;
