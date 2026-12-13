//! Optional Cargo-feature-gated in-process FFI provider adapters (`backend-llamacpp`,
//! `backend-candle`).
//!
//! Both features are **disabled by default** so `cargo build` and `cargo test` require only
//! a pure-Rust toolchain with zero C/C++/CMake/CUDA prerequisites.

/// Lists optional in-process FFI provider features compiled into this binary.
pub fn compiled_ffi_backends() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(feature = "backend-llamacpp")]
    out.push("backend-llamacpp");
    #[cfg(feature = "backend-candle")]
    out.push("backend-candle");
    out
}

#[cfg(feature = "backend-llamacpp")]
pub mod llamacpp {
    use crate::providers::{InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel};
    use anyhow::{bail, Result};
    use std::path::PathBuf;
    use std::sync::Arc;

    /// In-process `llama.cpp` FFI provider slot (compiled only when `backend-llamacpp` is enabled).
    pub struct LlamaCppFfiProvider {
        pub id: String,
        pub models_dir: PathBuf,
    }

    impl LlamaCppFfiProvider {
        pub fn new(id: impl Into<String>, models_dir: PathBuf) -> Self {
            Self { id: id.into(), models_dir }
        }
    }

    impl InferenceProvider for LlamaCppFfiProvider {
        fn id(&self) -> &str {
            &self.id
        }
        fn kind(&self) -> &'static str {
            "ffi_llamacpp"
        }
        fn health(&self) -> ProviderHealth {
            ProviderHealth {
                provider_id: self.id.clone(),
                kind: self.kind().into(),
                healthy: self.models_dir.is_dir(),
                detail: format!("backend-llamacpp compiled ({})", self.models_dir.display()),
                compiled_ffi: super::compiled_ffi_backends().into_iter().map(String::from).collect(),
            }
        }
        fn discover(&self) -> Result<Vec<ModelDescriptor>> {
            Ok(Vec::new())
        }
        fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
            bail!("backend-llamacpp FFI bridge enabled; attach llama.cpp runtime library to load `{model_id}`")
        }
    }
}

#[cfg(feature = "backend-candle")]
pub mod candle {
    use crate::providers::{InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel};
    use anyhow::{bail, Result};
    use std::path::PathBuf;
    use std::sync::Arc;

    /// In-process `candle` runtime provider slot (compiled only when `backend-candle` is enabled).
    pub struct CandleFfiProvider {
        pub id: String,
        pub models_dir: PathBuf,
    }

    impl CandleFfiProvider {
        pub fn new(id: impl Into<String>, models_dir: PathBuf) -> Self {
            Self { id: id.into(), models_dir }
        }
    }

    impl InferenceProvider for CandleFfiProvider {
        fn id(&self) -> &str {
            &self.id
        }
        fn kind(&self) -> &'static str {
            "ffi_candle"
        }
        fn health(&self) -> ProviderHealth {
            ProviderHealth {
                provider_id: self.id.clone(),
                kind: self.kind().into(),
                healthy: self.models_dir.is_dir(),
                detail: format!("backend-candle compiled ({})", self.models_dir.display()),
                compiled_ffi: super::compiled_ffi_backends().into_iter().map(String::from).collect(),
            }
        }
        fn discover(&self) -> Result<Vec<ModelDescriptor>> {
            Ok(Vec::new())
        }
        fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
            bail!("backend-candle runtime slot enabled; attach candle-transformers backend to load `{model_id}`")
        }
    }
}
