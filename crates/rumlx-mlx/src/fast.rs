use std::ffi::{CString, c_char};

use crate::array::{Dtype, MlxArray, RawArrayVec, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};

/// Fused MLX RMSNorm (`mlx_fast_rms_norm`).
pub fn rms_norm(
    x: &MlxArray,
    weight: Option<&MlxArray>,
    eps: f32,
) -> Result<MlxArray, MlxError> {
    let w_raw = weight.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fast_rms_norm(&mut res, x.raw(), w_raw, eps, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_fast_rms_norm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Fused MLX LayerNorm (`mlx_fast_layer_norm`).
pub fn layer_norm(
    x: &MlxArray,
    weight: Option<&MlxArray>,
    bias: Option<&MlxArray>,
    eps: f32,
) -> Result<MlxArray, MlxError> {
    let w_raw = weight.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let b_raw = bias.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fast_layer_norm(&mut res, x.raw(), w_raw, b_raw, eps, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_fast_layer_norm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Fused Rotary Position Embedding (`mlx_fast_rope`).
pub fn rope(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    base: Option<f32>,
    scale: f32,
    offset: i32,
    freqs: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let base_opt = match base {
        Some(value) => mlx_sys::mlx_optional_float {
            value,
            has_value: true,
        },
        None => mlx_sys::mlx_optional_float {
            value: 0.0,
            has_value: false,
        },
    };
    let freqs_raw = freqs.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fast_rope(
            &mut res,
            x.raw(),
            dims,
            traditional,
            base_opt,
            scale,
            offset,
            freqs_raw,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_fast_rope") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Fused Rotary Position Embedding with dynamic tensor offset (`mlx_fast_rope_dynamic`).
pub fn rope_dynamic(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    base: Option<f32>,
    scale: f32,
    offset: &MlxArray,
    freqs: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let base_opt = match base {
        Some(value) => mlx_sys::mlx_optional_float {
            value,
            has_value: true,
        },
        None => mlx_sys::mlx_optional_float {
            value: 0.0,
            has_value: false,
        },
    };
    let freqs_raw = freqs.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fast_rope_dynamic(
            &mut res,
            x.raw(),
            dims,
            traditional,
            base_opt,
            scale,
            offset.raw(),
            freqs_raw,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_fast_rope_dynamic") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Fused Scaled Dot-Product Attention (`mlx_fast_scaled_dot_product_attention`).
///
/// `mask_mode`: `""` (no mask), `"causal"`, or `"array"` (with `mask_arr`).
pub fn scaled_dot_product_attention(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    mask_mode: &str,
    mask_arr: Option<&MlxArray>,
    sinks: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    scaled_dot_product_attention_ex(
        queries, keys, values, scale, mask_mode, mask_arr, sinks, None, false,
    )
}

/// Extended Fused Scaled Dot-Product Attention (`mlx_fast_scaled_dot_product_attention_ex`,
/// MLX v0.32.5) supporting sliding-window attention (`window_size`, pass `None` for no window)
/// and `force_fused`.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_ex(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    mask_mode: &str,
    mask_arr: Option<&MlxArray>,
    sinks: Option<&MlxArray>,
    window_size: Option<i32>,
    force_fused: bool,
) -> Result<MlxArray, MlxError> {
    let c_mode = CString::new(mask_mode)
        .map_err(|e| MlxError::InvalidArg(format!("mask_mode contains NUL: {e}")))?;
    let mask_raw = mask_arr
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let sinks_raw = sinks.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let win = window_size.unwrap_or(-1);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fast_scaled_dot_product_attention_ex(
            &mut res,
            queries.raw(),
            keys.raw(),
            values.raw(),
            scale,
            win,
            c_mode.as_ptr(),
            mask_raw,
            sinks_raw,
            force_fused,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_fast_scaled_dot_product_attention_ex") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Compile-time template specialization argument for [`MetalKernel::apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateArg {
    Dtype(Dtype),
    Int(i32),
    Bool(bool),
}

struct RawStringVec {
    raw: mlx_sys::mlx_vector_string,
}

impl RawStringVec {
    fn from_strs(names: &[&str]) -> Result<Self, MlxError> {
        let cstrings: Vec<CString> = names
            .iter()
            .map(|s| {
                CString::new(*s)
                    .map_err(|e| MlxError::InvalidArg(format!("kernel arg name has NUL: {e}")))
            })
            .collect::<Result<_, _>>()?;
        let mut ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();
        let raw = unsafe { mlx_sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) };
        Ok(Self { raw })
    }

    fn raw(&self) -> mlx_sys::mlx_vector_string {
        self.raw
    }
}

impl Drop for RawStringVec {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_vector_string_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

struct RawMetalKernelConfig {
    raw: mlx_sys::mlx_fast_metal_kernel_config,
}

impl RawMetalKernelConfig {
    fn new() -> Self {
        let raw = unsafe { mlx_sys::mlx_fast_metal_kernel_config_new() };
        Self { raw }
    }

    fn raw(&self) -> mlx_sys::mlx_fast_metal_kernel_config {
        self.raw
    }
}

impl Drop for RawMetalKernelConfig {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_fast_metal_kernel_config_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

/// Safe RAII wrapper around `mlx_fast_metal_kernel` for compiling and launching
/// custom Metal compute shaders directly inside the MLX lazy graph.
pub struct MetalKernel {
    raw: mlx_sys::mlx_fast_metal_kernel,
}

// SAFETY: `mlx_fast_metal_kernel` holds an immutable compiled kernel definition
// dispatched via thread-safe MLX Metal device caches.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

impl MetalKernel {
    /// Compiles/registers a custom MLX Metal kernel body.
    pub fn new(
        name: &str,
        input_names: &[&str],
        output_names: &[&str],
        source: &str,
        header: &str,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) -> Result<Self, MlxError> {
        let c_name = CString::new(name)
            .map_err(|e| MlxError::InvalidArg(format!("kernel name has NUL: {e}")))?;
        let c_source = CString::new(source)
            .map_err(|e| MlxError::InvalidArg(format!("kernel source has NUL: {e}")))?;
        let c_header = CString::new(header)
            .map_err(|e| MlxError::InvalidArg(format!("kernel header has NUL: {e}")))?;
        let in_vec = RawStringVec::from_strs(input_names)?;
        let out_vec = RawStringVec::from_strs(output_names)?;

        clear_last_error();
        let raw = unsafe {
            mlx_sys::mlx_fast_metal_kernel_new(
                c_name.as_ptr(),
                in_vec.raw(),
                out_vec.raw(),
                c_source.as_ptr(),
                c_header.as_ptr(),
                ensure_row_contiguous,
                atomic_outputs,
            )
        };
        if raw.ctx.is_null() {
            return Err(MlxError::CApi(format!(
                "mlx_fast_metal_kernel_new('{name}') returned null"
            )));
        }
        Ok(Self { raw })
    }

    /// Dispatches the Metal kernel on the default GPU stream with the given
    /// inputs, output specs, grid/threadgroup dimensions, and template args.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        inputs: &[&MlxArray],
        output_shapes: &[&[i32]],
        output_dtypes: &[Dtype],
        grid: (i32, i32, i32),
        threadgroup: (i32, i32, i32),
        template_args: &[(&str, TemplateArg)],
        init_value: Option<f32>,
        verbose: bool,
    ) -> Result<Vec<MlxArray>, MlxError> {
        if output_shapes.len() != output_dtypes.len() {
            return Err(MlxError::InvalidArg(format!(
                "output_shapes len ({}) != output_dtypes len ({})",
                output_shapes.len(),
                output_dtypes.len()
            )));
        }

        let cfg = RawMetalKernelConfig::new();
        for (shape, &dtype) in output_shapes.iter().zip(output_dtypes.iter()) {
            clear_last_error();
            let rc = unsafe {
                mlx_sys::mlx_fast_metal_kernel_config_add_output_arg(
                    cfg.raw(),
                    shape.as_ptr(),
                    shape.len(),
                    dtype.to_mlx(),
                )
            };
            check_status(rc, "mlx_fast_metal_kernel_config_add_output_arg")?;
        }

        clear_last_error();
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_config_set_grid(cfg.raw(), grid.0, grid.1, grid.2)
        };
        check_status(rc, "mlx_fast_metal_kernel_config_set_grid")?;

        clear_last_error();
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_config_set_thread_group(
                cfg.raw(),
                threadgroup.0,
                threadgroup.1,
                threadgroup.2,
            )
        };
        check_status(rc, "mlx_fast_metal_kernel_config_set_thread_group")?;

        if let Some(val) = init_value {
            clear_last_error();
            let rc = unsafe {
                mlx_sys::mlx_fast_metal_kernel_config_set_init_value(cfg.raw(), val)
            };
            check_status(rc, "mlx_fast_metal_kernel_config_set_init_value")?;
        }

        if verbose {
            clear_last_error();
            let rc =
                unsafe { mlx_sys::mlx_fast_metal_kernel_config_set_verbose(cfg.raw(), true) };
            check_status(rc, "mlx_fast_metal_kernel_config_set_verbose")?;
        }

        for &(tname, targ) in template_args {
            let c_tname = CString::new(tname)
                .map_err(|e| MlxError::InvalidArg(format!("template arg name has NUL: {e}")))?;
            clear_last_error();
            let rc = match targ {
                TemplateArg::Dtype(dt) => unsafe {
                    mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                        cfg.raw(),
                        c_tname.as_ptr(),
                        dt.to_mlx(),
                    )
                },
                TemplateArg::Int(v) => unsafe {
                    mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                        cfg.raw(),
                        c_tname.as_ptr(),
                        v,
                    )
                },
                TemplateArg::Bool(v) => unsafe {
                    mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_bool(
                        cfg.raw(),
                        c_tname.as_ptr(),
                        v,
                    )
                },
            };
            check_status(rc, "mlx_fast_metal_kernel_config_add_template_arg")?;
        }

        let in_vec = RawArrayVec::from_slice(inputs);
        let mut out_vec = RawArrayVec::new_empty();
        clear_last_error();
        let rc = unsafe {
            mlx_sys::mlx_fast_metal_kernel_apply(
                out_vec.raw_mut(),
                self.raw,
                in_vec.raw(),
                cfg.raw(),
                default_gpu_stream(),
            )
        };
        check_status(rc, "mlx_fast_metal_kernel_apply")?;
        out_vec.to_arrays()
    }
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            unsafe {
                mlx_sys::mlx_fast_metal_kernel_free(self.raw);
            }
            self.raw.ctx = std::ptr::null_mut();
        }
    }
}

/// Convenience constructor for [`MetalKernel`].
pub fn metal_kernel(
    name: &str,
    input_names: &[&str],
    output_names: &[&str],
    source: &str,
    header: &str,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) -> Result<MetalKernel, MlxError> {
    MetalKernel::new(
        name,
        input_names,
        output_names,
        source,
        header,
        ensure_row_contiguous,
        atomic_outputs,
    )
}
