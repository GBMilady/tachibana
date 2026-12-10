//! tachibana: a native evaluation engine for the Lain64 N64 language models.
//!
//! `reference/lain_model.py` in the models root is the ground truth; `model` ports its
//! forward pass, `quant` its fake-quantization, `tok` the LNKT v1 tokenizer.

pub mod agent;
pub mod auth;
pub mod blas;
pub mod bulk;
pub mod bus;
pub mod chat;
pub mod client;
pub mod cluster;
pub mod config;
pub mod corpus;
pub mod eval;
pub mod flag;
pub mod gen;
pub mod golden;
pub mod harness;
pub mod hash;
pub mod latent;
pub mod lora;
pub mod mcp;
pub mod model;
pub mod modeldiff;
pub mod ops;
pub mod precision;
pub mod quant;
pub mod registry;
pub mod resources;
pub mod rl;
pub mod runs;
pub mod sample;
pub mod scheduler;
pub mod script;
pub mod server;
pub mod settings;
pub mod steer;
pub mod themes;
pub mod tok;
pub mod trace;
pub mod ui;
pub mod variant;
pub mod watch;
pub mod web;
pub mod workflow;
