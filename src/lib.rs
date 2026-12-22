//! tachibana: a native evaluation engine for the Lain64 N64 language models.
//!
//! The portable pure-Rust inference core lives in `crates/tachibana-core` and is
//! re-exported here (`blas`, `config`, `gen`, `lora`, `model`, `quant`, `sample`,
//! `tok`, `variant`) so every consumer keeps a single stable module hierarchy.

pub use tachibana_core::{arch, backend, batch, blas, bytesource, capabilities, chat_template, config, gen, gguf, gpu, lora, model, peft, quant, quant_kernels, sample, spectral, state, tensor, tok, tokenizer, transformer, variant, workspace};

pub mod agent;
pub mod auth;
pub mod bulk;
pub mod bus;
pub mod chat;
pub mod client;
pub mod cluster;
pub mod corpus;
pub mod eval;
pub mod flag;
pub mod golden;
pub mod harness;
pub use providers::gpu_guard;
pub mod hash;
pub mod latent;
pub mod mcp;
pub mod modeldiff;
pub mod ops;
pub mod precision;
pub mod providers;
pub mod registry;
pub mod resources;
pub mod rl;
pub mod runs;
pub mod scheduler;
pub mod script;
pub mod server;
pub mod settings;
pub mod steer;
pub mod themes;
pub mod trace;
pub mod ui;
pub mod watch;
pub mod web;
pub mod workflow;
