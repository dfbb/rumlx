//! Safe Rust bindings for MLX graph compilation (`mlx_compile` / `mlx_detail_compile`).
//!
//! Compiling pure MLX subgraphs fuses elementwise chains (e.g. LayerNorm+modulate,
//! SwiGLU, residual+gate, Euler step, Hyper-Connections) into fewer Metal kernels
//! with reduced intermediate DRAM traffic.
//!
//! # Important caveat
//! Do **not** compile functions that mutate `mlx::core::random` RNG state across
//! threads without passing explicit PRNG keys (see `3rd/omlx/omlx/utils/sampling.py`).

use std::ffi::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::array::{MlxArray, RawArrayVec};
use crate::error::{MlxError, check_status, clear_last_error, ensure_error_handler_installed};

static NEXT_COMPILE_FUN_ID: AtomicUsize = AtomicUsize::new(1);

/// Controls MLX's global graph compilation mode (`mlx_compile_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompileMode {
    Disabled,
    NoSimplify,
    NoFuse,
    Enabled,
}

impl CompileMode {
    pub fn to_mlx(self) -> mlx_sys::mlx_compile_mode {
        match self {
            Self::Disabled => mlx_sys::mlx_compile_mode__MLX_COMPILE_MODE_DISABLED,
            Self::NoSimplify => mlx_sys::mlx_compile_mode__MLX_COMPILE_MODE_NO_SIMPLIFY,
            Self::NoFuse => mlx_sys::mlx_compile_mode__MLX_COMPILE_MODE_NO_FUSE,
            Self::Enabled => mlx_sys::mlx_compile_mode__MLX_COMPILE_MODE_ENABLED,
        }
    }
}

/// Globally enables MLX graph compilation (`mlx_enable_compile`).
pub fn enable_compile() -> Result<(), MlxError> {
    ensure_error_handler_installed();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_enable_compile() };
    check_status(rc, "mlx_enable_compile")
}

/// Globally disables MLX graph compilation (`mlx_disable_compile`).
pub fn disable_compile() -> Result<(), MlxError> {
    ensure_error_handler_installed();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_disable_compile() };
    check_status(rc, "mlx_disable_compile")
}

/// Sets MLX's global compilation mode (`mlx_set_compile_mode`).
pub fn set_compile_mode(mode: CompileMode) -> Result<(), MlxError> {
    ensure_error_handler_installed();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_set_compile_mode(mode.to_mlx()) };
    check_status(rc, "mlx_set_compile_mode")
}

/// Clears all entries from MLX's internal compiled-graph cache
/// (`mlx_detail_compile_clear_cache`).
pub fn clear_compile_cache() -> Result<(), MlxError> {
    ensure_error_handler_installed();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_detail_compile_clear_cache() };
    check_status(rc, "mlx_detail_compile_clear_cache")
}

type BoxedCompileFn = Box<dyn Fn(&[MlxArray]) -> Result<Vec<MlxArray>, MlxError> + Send + Sync>;

struct CompilePayload {
    func: BoxedCompileFn,
    last_err: Arc<Mutex<Option<MlxError>>>,
}

fn extract_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

unsafe extern "C" fn compile_trampoline(
    res: *mut mlx_sys::mlx_vector_array,
    input: mlx_sys::mlx_vector_array,
    payload_ptr: *mut c_void,
) -> c_int {
    if payload_ptr.is_null() || res.is_null() {
        return 1;
    }
    // SAFETY: `payload_ptr` is owned by the C++ `std::shared_ptr<void>` inside
    // `mlx_closure_new_func_payload` and remains alive for the full call.
    let payload = unsafe { &*(payload_ptr as *const CompilePayload) };

    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<MlxArray>, MlxError> {
        let len = unsafe { mlx_sys::mlx_vector_array_size(input) };
        let mut inputs = Vec::with_capacity(len);
        for i in 0..len {
            let mut elem = MlxArray::new_empty_raw();
            clear_last_error();
            let rc = unsafe { mlx_sys::mlx_vector_array_get(&mut elem, input, i) };
            if let Err(e) = check_status(rc, "mlx_vector_array_get") {
                unsafe { mlx_sys::mlx_array_free(elem) };
                return Err(e);
            }
            inputs.push(unsafe { MlxArray::from_raw(elem) });
        }
        (payload.func)(&inputs)
    }));

    match outcome {
        Ok(Ok(outputs)) => {
            let refs: Vec<&MlxArray> = outputs.iter().collect();
            let out_vec = RawArrayVec::from_slice(&refs);
            clear_last_error();
            let rc = unsafe { mlx_sys::mlx_vector_array_set(res, out_vec.raw()) };
            if rc != 0 {
                let err = check_status(rc, "mlx_vector_array_set").unwrap_err();
                if let Ok(mut slot) = payload.last_err.lock() {
                    *slot = Some(err);
                }
                1
            } else {
                0
            }
        }
        Ok(Err(err)) => {
            if let Ok(mut slot) = payload.last_err.lock() {
                *slot = Some(err);
            }
            1
        }
        Err(panic_val) => {
            let msg = extract_panic_message(panic_val);
            if let Ok(mut slot) = payload.last_err.lock() {
                *slot = Some(MlxError::CApi(format!(
                    "CompiledFn closure panicked: {msg}"
                )));
            }
            1
        }
    }
}

unsafe extern "C" fn compile_payload_dtor(payload_ptr: *mut c_void) {
    if !payload_ptr.is_null() {
        // SAFETY: Allocated via `Box::into_raw(Box::new(CompilePayload { .. }))`
        // and destroyed once when the last C++ `std::shared_ptr` reference drops.
        unsafe {
            drop(Box::from_raw(payload_ptr as *mut CompilePayload));
        }
    }
}

/// Safe, panic-catching, RAII-managed MLX compiled graph function.
///
/// Wraps `mlx_detail_compile` with a unique monotonic `fun_id` and automatically
/// erases its compiled cache entry (`mlx_detail_compile_erase`) and frees the
/// underlying C++ closure on [`Drop`].
pub struct CompiledFn {
    fun_id: usize,
    shapeless: bool,
    compiled_cls: mlx_sys::mlx_closure,
    last_err: Arc<Mutex<Option<MlxError>>>,
}

// SAFETY: `CompiledFn` owns a compiled `mlx_closure` whose Rust payload is `Send + Sync`
// and whose error slot is protected by a `Mutex`. Callers serialize MLX GPU graph
// execution via `MlxGpuExecutor`.
unsafe impl Send for CompiledFn {}
unsafe impl Sync for CompiledFn {}

impl CompiledFn {
    /// Compiles `f` into an MLX compiled graph function.
    ///
    /// When `shapeless == true`, MLX compiles a shape-polymorphic graph so
    /// variable-length inputs (e.g. changing sequence lengths) reuse the same
    /// compiled graph without recompilation.
    pub fn new<F>(shapeless: bool, f: F) -> Result<Self, MlxError>
    where
        F: Fn(&[MlxArray]) -> Result<Vec<MlxArray>, MlxError> + Send + Sync + 'static,
    {
        Self::with_constants(shapeless, &[], f)
    }

    /// Shorthand for `CompiledFn::new(false, f)`.
    pub fn compile<F>(f: F) -> Result<Self, MlxError>
    where
        F: Fn(&[MlxArray]) -> Result<Vec<MlxArray>, MlxError> + Send + Sync + 'static,
    {
        Self::new(false, f)
    }

    /// Shorthand for `CompiledFn::new(true, f)` (shape-polymorphic compilation).
    pub fn compile_shapeless<F>(f: F) -> Result<Self, MlxError>
    where
        F: Fn(&[MlxArray]) -> Result<Vec<MlxArray>, MlxError> + Send + Sync + 'static,
    {
        Self::new(true, f)
    }

    /// Compiles `f` with explicit MLX compile-cache `constants` keys (useful when
    /// differentiating static hyperparameters baked into the closure).
    pub fn with_constants<F>(shapeless: bool, constants: &[u64], f: F) -> Result<Self, MlxError>
    where
        F: Fn(&[MlxArray]) -> Result<Vec<MlxArray>, MlxError> + Send + Sync + 'static,
    {
        ensure_error_handler_installed();

        let fun_id = NEXT_COMPILE_FUN_ID.fetch_add(1, Ordering::Relaxed);
        let last_err = Arc::new(Mutex::new(None));
        let payload = Box::new(CompilePayload {
            func: Box::new(f),
            last_err: Arc::clone(&last_err),
        });
        let payload_ptr = Box::into_raw(payload) as *mut c_void;

        clear_last_error();
        let raw_cls = unsafe {
            mlx_sys::mlx_closure_new_func_payload(
                Some(compile_trampoline),
                payload_ptr,
                Some(compile_payload_dtor),
            )
        };
        if raw_cls.ctx.is_null() {
            return Err(MlxError::CApi(
                "mlx_closure_new_func_payload returned null".into(),
            ));
        }

        let mut compiled_cls = unsafe { mlx_sys::mlx_closure_new() };
        clear_last_error();
        let rc = unsafe {
            mlx_sys::mlx_detail_compile(
                &mut compiled_cls,
                raw_cls,
                fun_id,
                shapeless,
                if constants.is_empty() {
                    std::ptr::null()
                } else {
                    constants.as_ptr()
                },
                constants.len(),
            )
        };
        // `mlx_detail_compile` clones the internal C++ std::function (sharing the payload
        // `std::shared_ptr`), so `raw_cls` can always be freed immediately.
        unsafe {
            mlx_sys::mlx_closure_free(raw_cls);
        }

        if let Err(e) = check_status(rc, "mlx_detail_compile") {
            unsafe {
                mlx_sys::mlx_closure_free(compiled_cls);
            }
            return Err(e);
        }

        Ok(Self {
            fun_id,
            shapeless,
            compiled_cls,
            last_err,
        })
    }

    /// Returns whether this compiled function was created with `shapeless = true`.
    #[inline]
    pub fn is_shapeless(&self) -> bool {
        self.shapeless
    }

    /// Returns the unique cache identifier registered with MLX's compiler cache.
    #[inline]
    pub fn fun_id(&self) -> usize {
        self.fun_id
    }

    /// Invokes the compiled function with `inputs` and returns its lazy output arrays.
    pub fn call(&self, inputs: &[&MlxArray]) -> Result<Vec<MlxArray>, MlxError> {
        if let Ok(mut slot) = self.last_err.lock() {
            *slot = None;
        }
        let in_vec = RawArrayVec::from_slice(inputs);
        let mut out_vec = RawArrayVec::new_empty();
        clear_last_error();
        let rc = unsafe {
            mlx_sys::mlx_closure_apply(out_vec.raw_mut(), self.compiled_cls, in_vec.raw())
        };
        if rc != 0 {
            if let Ok(mut slot) = self.last_err.lock()
                && let Some(err) = slot.take()
            {
                return Err(err);
            }
            check_status(rc, "mlx_closure_apply")?;
        }
        out_vec.to_arrays()
    }

    /// Convenience helper for single-output compiled functions.
    pub fn call_one(&self, inputs: &[&MlxArray]) -> Result<MlxArray, MlxError> {
        let mut outs = self.call(inputs)?;
        if outs.len() != 1 {
            return Err(MlxError::InvalidArg(format!(
                "CompiledFn::call_one expected 1 output, got {}",
                outs.len()
            )));
        }
        Ok(outs.pop().unwrap())
    }
}

impl Drop for CompiledFn {
    fn drop(&mut self) {
        if !self.compiled_cls.ctx.is_null() {
            unsafe {
                let _ = mlx_sys::mlx_detail_compile_erase(self.fun_id);
                mlx_sys::mlx_closure_free(self.compiled_cls);
            }
            self.compiled_cls.ctx = std::ptr::null_mut();
        }
    }
}
