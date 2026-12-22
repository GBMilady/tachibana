//! `tachibana-core`: portable, zero-server-dependency pure-Rust inference core,
//! compute backends, zero-allocation workspace, quantization engine, LNKT tokenizer,
//! Cart-LoRA adapter runtime, and white-box probe/surgery engine for Tachibana.

pub mod arch;
pub mod backend;
pub mod batch;
pub mod blas;
pub mod bytesource;
pub mod capabilities;
pub mod chat_template;
pub mod config;
pub mod gen;
pub mod gguf;
pub mod gpu;
pub mod lora;
pub mod model;
pub mod peft;
pub mod pool;
pub mod quant;
pub mod quant_kernels;
pub mod sample;
pub mod spectral;
pub mod state;
pub mod tensor;
pub mod tok;
pub mod tokenizer;
pub mod transformer;
pub mod variant;
pub mod workspace;
