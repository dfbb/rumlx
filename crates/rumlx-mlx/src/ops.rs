use std::ffi::CString;

use crate::array::{Dtype, MlxArray, RawArrayVec, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};

#[inline]
fn opt_int(val: Option<i32>) -> mlx_sys::mlx_optional_int {
    match val {
        Some(value) => mlx_sys::mlx_optional_int {
            value,
            has_value: true,
        },
        None => mlx_sys::mlx_optional_int {
            value: 0,
            has_value: false,
        },
    }
}

#[inline]
fn opt_float(val: Option<f32>) -> mlx_sys::mlx_optional_float {
    match val {
        Some(value) => mlx_sys::mlx_optional_float {
            value,
            has_value: true,
        },
        None => mlx_sys::mlx_optional_float {
            value: 0.0,
            has_value: false,
        },
    }
}

#[inline]
fn opt_dtype(val: Option<Dtype>) -> mlx_sys::mlx_optional_dtype {
    match val {
        Some(d) => mlx_sys::mlx_optional_dtype {
            value: d.to_mlx(),
            has_value: true,
        },
        None => mlx_sys::mlx_optional_dtype {
            value: mlx_sys::mlx_dtype__MLX_FLOAT32,
            has_value: false,
        },
    }
}

#[inline]
fn cstring(s: &str, name: &str) -> Result<CString, MlxError> {
    CString::new(s)
        .map_err(|e| MlxError::InvalidArg(format!("{name} contains interior NUL: {e}")))
}

#[inline]
fn normalize_axis(axis: i32, ndim: usize) -> Result<usize, MlxError> {
    let nd = ndim as i32;
    let norm = if axis < 0 { axis + nd } else { axis };
    if norm < 0 || norm >= nd {
        return Err(MlxError::InvalidArg(format!(
            "axis {axis} out of bounds for ndim {ndim}"
        )));
    }
    Ok(norm as usize)
}

macro_rules! unary_op {
    ($fn_name:ident, $ffi:ident) => {
        pub fn $fn_name(a: &MlxArray) -> Result<MlxArray, MlxError> {
            let mut res = MlxArray::new_empty_raw();
            clear_last_error();
            let rc = unsafe { mlx_sys::$ffi(&mut res, a.raw(), default_gpu_stream()) };
            if let Err(e) = check_status(rc, stringify!($ffi)) {
                unsafe { mlx_sys::mlx_array_free(res) };
                return Err(e);
            }
            Ok(unsafe { MlxArray::from_raw(res) })
        }
    };
}

macro_rules! binary_op {
    ($fn_name:ident, $ffi:ident) => {
        pub fn $fn_name(a: &MlxArray, b: &MlxArray) -> Result<MlxArray, MlxError> {
            let mut res = MlxArray::new_empty_raw();
            clear_last_error();
            let rc = unsafe { mlx_sys::$ffi(&mut res, a.raw(), b.raw(), default_gpu_stream()) };
            if let Err(e) = check_status(rc, stringify!($ffi)) {
                unsafe { mlx_sys::mlx_array_free(res) };
                return Err(e);
            }
            Ok(unsafe { MlxArray::from_raw(res) })
        }
    };
}

// ============================================================================
// Creation ops
// ============================================================================

pub fn zeros(shape: &[i32], dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_zeros(
            &mut res,
            shape.as_ptr(),
            shape.len(),
            dtype.to_mlx(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_zeros") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn zeros_like(a: &MlxArray) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_zeros_like(&mut res, a.raw(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_zeros_like") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn ones(shape: &[i32], dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_ones(
            &mut res,
            shape.as_ptr(),
            shape.len(),
            dtype.to_mlx(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_ones") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn ones_like(a: &MlxArray) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_ones_like(&mut res, a.raw(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_ones_like") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn full(shape: &[i32], vals: &MlxArray, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_full(
            &mut res,
            shape.as_ptr(),
            shape.len(),
            vals.raw(),
            dtype.to_mlx(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_full") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn arange(start: f64, stop: f64, step: f64, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_arange(
            &mut res,
            start,
            stop,
            step,
            dtype.to_mlx(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_arange") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn linspace(start: f64, stop: f64, num: i32, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_linspace(
            &mut res,
            start,
            stop,
            num,
            dtype.to_mlx(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_linspace") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn eye(n: i32, m: i32, k: i32, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_eye(&mut res, n, m, k, dtype.to_mlx(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_eye") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn tri(n: i32, m: i32, k: i32, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_tri(&mut res, n, m, k, dtype.to_mlx(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_tri") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn tril(x: &MlxArray, k: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_tril(&mut res, x.raw(), k, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_tril") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn triu(x: &MlxArray, k: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_triu(&mut res, x.raw(), k, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_triu") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Type, layout & shape ops
// ============================================================================

pub fn astype(a: &MlxArray, dtype: Dtype) -> Result<MlxArray, MlxError> {
    if a.dtype() == dtype {
        return Ok(a.clone());
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_astype(&mut res, a.raw(), dtype.to_mlx(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_astype") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn view(a: &MlxArray, dtype: Dtype) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_view(&mut res, a.raw(), dtype.to_mlx(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_view") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Creates a strided view into `a` with the given `shape`, element `strides`,
/// and starting element `offset` (`mlx_as_strided`).
pub fn as_strided(
    a: &MlxArray,
    shape: &[i32],
    strides: &[i64],
    offset: usize,
) -> Result<MlxArray, MlxError> {
    if shape.len() != strides.len() {
        return Err(MlxError::InvalidArg(format!(
            "as_strided shape len ({}) != strides len ({})",
            shape.len(),
            strides.len()
        )));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_as_strided(
            &mut res,
            a.raw(),
            shape.as_ptr(),
            shape.len(),
            strides.as_ptr(),
            strides.len(),
            offset,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_as_strided") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn contiguous(a: &MlxArray, allow_col_major: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_contiguous(&mut res, a.raw(), allow_col_major, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_contiguous") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

unary_op!(copy, mlx_copy);
unary_op!(stop_gradient, mlx_stop_gradient);
unary_op!(transpose, mlx_transpose);

pub fn reshape(a: &MlxArray, shape: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_reshape(
            &mut res,
            a.raw(),
            shape.as_ptr(),
            shape.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_reshape") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn flatten(a: &MlxArray, start_axis: i32, end_axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_flatten(
            &mut res,
            a.raw(),
            start_axis,
            end_axis,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_flatten") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn unflatten(a: &MlxArray, axis: i32, shape: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_unflatten(
            &mut res,
            a.raw(),
            axis,
            shape.as_ptr(),
            shape.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_unflatten") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn squeeze(a: &MlxArray) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_squeeze(&mut res, a.raw(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_squeeze") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn squeeze_axis(a: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_squeeze_axis(&mut res, a.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_squeeze_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn squeeze_axes(a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_squeeze_axes(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_squeeze_axes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn expand_dims(a: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_expand_dims(&mut res, a.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_expand_dims") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn expand_dims_axes(a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_expand_dims_axes(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_expand_dims_axes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn transpose_axes(a: &MlxArray, axes: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_transpose_axes(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_transpose_axes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn swapaxes(a: &MlxArray, axis1: i32, axis2: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_swapaxes(&mut res, a.raw(), axis1, axis2, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_swapaxes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn moveaxis(a: &MlxArray, source: i32, destination: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_moveaxis(&mut res, a.raw(), source, destination, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_moveaxis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn broadcast_to(a: &MlxArray, shape: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_broadcast_to(
            &mut res,
            a.raw(),
            shape.as_ptr(),
            shape.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_broadcast_to") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn tile(a: &MlxArray, reps: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_tile(
            &mut res,
            a.raw(),
            reps.as_ptr(),
            reps.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_tile") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn repeat_axis(a: &MlxArray, repeats: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_repeat_axis(&mut res, a.raw(), repeats, axis, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_repeat_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn pad(
    a: &MlxArray,
    axes: &[i32],
    low_pad: &[i32],
    high_pad: &[i32],
    pad_value: &MlxArray,
    mode: &str,
) -> Result<MlxArray, MlxError> {
    let c_mode = cstring(mode, "pad mode")?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_pad(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            low_pad.as_ptr(),
            low_pad.len(),
            high_pad.as_ptr(),
            high_pad.len(),
            pad_value.raw(),
            c_mode.as_ptr(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_pad") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn roll_axis(a: &MlxArray, shift: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let shifts = [shift];
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_roll_axis(
            &mut res,
            a.raw(),
            shifts.as_ptr(),
            shifts.len(),
            axis,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_roll_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Indexing, slicing & combining
// ============================================================================

pub fn slice(
    a: &MlxArray,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_slice(
            &mut res,
            a.raw(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_slice") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Slices a single `axis` over `[start..stop)` (supporting negative `axis`,
/// `start`, and `stop` indices).
pub fn slice_axis(a: &MlxArray, axis: i32, start: i32, stop: i32) -> Result<MlxArray, MlxError> {
    let shape = a.shape();
    let ax = normalize_axis(axis, shape.len())?;
    let dim = shape[ax];
    let s0 = if start < 0 { (dim + start).max(0) } else { start.min(dim) };
    let s1 = if stop < 0 { (dim + stop).max(0) } else { stop.min(dim) };
    let mut starts = vec![0i32; shape.len()];
    let mut stops = shape;
    let strides = vec![1i32; starts.len()];
    starts[ax] = s0;
    stops[ax] = s1.max(s0);
    slice(a, &starts, &stops, &strides)
}

pub fn slice_update(
    src: &MlxArray,
    update: &MlxArray,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_slice_update(
            &mut res,
            src.raw(),
            update.raw(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_slice_update") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn slice_update_axis(
    src: &MlxArray,
    update: &MlxArray,
    axis: i32,
    start: i32,
    stop: i32,
) -> Result<MlxArray, MlxError> {
    let shape = src.shape();
    let ax = normalize_axis(axis, shape.len())?;
    let mut starts = vec![0i32; shape.len()];
    let mut stops = shape;
    let strides = vec![1i32; starts.len()];
    starts[ax] = start;
    stops[ax] = stop;
    slice_update(src, update, &starts, &stops, &strides)
}

pub fn concatenate(arrays: &[&MlxArray], axis: i32) -> Result<MlxArray, MlxError> {
    if arrays.is_empty() {
        return Err(MlxError::InvalidArg(
            "concatenate requires at least one array".into(),
        ));
    }
    let vec = RawArrayVec::from_slice(arrays);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_concatenate_axis(&mut res, vec.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_concatenate_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn stack(arrays: &[&MlxArray], axis: i32) -> Result<MlxArray, MlxError> {
    if arrays.is_empty() {
        return Err(MlxError::InvalidArg(
            "stack requires at least one array".into(),
        ));
    }
    let vec = RawArrayVec::from_slice(arrays);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_stack_axis(&mut res, vec.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_stack_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn split(a: &MlxArray, num_splits: i32, axis: i32) -> Result<Vec<MlxArray>, MlxError> {
    let mut out = RawArrayVec::new_empty();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_split(
            out.raw_mut(),
            a.raw(),
            num_splits,
            axis,
            default_gpu_stream(),
        )
    };
    check_status(rc, "mlx_split")?;
    out.to_arrays()
}

pub fn split_sections(a: &MlxArray, indices: &[i32], axis: i32) -> Result<Vec<MlxArray>, MlxError> {
    let mut out = RawArrayVec::new_empty();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_split_sections(
            out.raw_mut(),
            a.raw(),
            indices.as_ptr(),
            indices.len(),
            axis,
            default_gpu_stream(),
        )
    };
    check_status(rc, "mlx_split_sections")?;
    out.to_arrays()
}

pub fn take(a: &MlxArray, indices: &MlxArray) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_take(&mut res, a.raw(), indices.raw(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_take") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn take_axis(a: &MlxArray, indices: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_take_axis(&mut res, a.raw(), indices.raw(), axis, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_take_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn take_along_axis(a: &MlxArray, indices: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_take_along_axis(&mut res, a.raw(), indices.raw(), axis, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_take_along_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn put_along_axis(
    a: &MlxArray,
    indices: &MlxArray,
    values: &MlxArray,
    axis: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_put_along_axis(
            &mut res,
            a.raw(),
            indices.raw(),
            values.raw(),
            axis,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_put_along_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn scatter_add_axis(
    a: &MlxArray,
    indices: &MlxArray,
    values: &MlxArray,
    axis: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_scatter_add_axis(
            &mut res,
            a.raw(),
            indices.raw(),
            values.raw(),
            axis,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_scatter_add_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn where_cond(
    condition: &MlxArray,
    x: &MlxArray,
    y: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_where(
            &mut res,
            condition.raw(),
            x.raw(),
            y.raw(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_where") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Elementwise unary, activations & binary ops
// ============================================================================

unary_op!(abs, mlx_abs);
unary_op!(negative, mlx_negative);
unary_op!(square, mlx_square);
unary_op!(sqrt, mlx_sqrt);
unary_op!(rsqrt, mlx_rsqrt);
unary_op!(reciprocal, mlx_reciprocal);
unary_op!(exp, mlx_exp);
unary_op!(expm1, mlx_expm1);
unary_op!(log, mlx_log);
unary_op!(log1p, mlx_log1p);
unary_op!(log2, mlx_log2);
unary_op!(sin, mlx_sin);
unary_op!(cos, mlx_cos);
unary_op!(tan, mlx_tan);
unary_op!(tanh, mlx_tanh);
unary_op!(erf, mlx_erf);
unary_op!(sigmoid, mlx_sigmoid);
unary_op!(floor, mlx_floor);
unary_op!(ceil, mlx_ceil);
unary_op!(sign, mlx_sign);
unary_op!(isnan, mlx_isnan);
unary_op!(isfinite, mlx_isfinite);
unary_op!(logical_not, mlx_logical_not);

/// SiLU / Swish activation: `x * sigmoid(x)`.
pub fn silu(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let sig = sigmoid(x)?;
    multiply(x, &sig)
}

/// Exact GELU activation: `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let inv_sqrt2 = astype(&MlxArray::from_f32(std::f32::consts::FRAC_1_SQRT_2), x.dtype())?;
    let one = astype(&MlxArray::from_f32(1.0), x.dtype())?;
    let half = astype(&MlxArray::from_f32(0.5), x.dtype())?;
    let scaled = multiply(x, &inv_sqrt2)?;
    let e = erf(&scaled)?;
    let factor = add(&one, &e)?;
    let hx = multiply(x, &half)?;
    multiply(&hx, &factor)
}

/// Tanh-approximate GELU activation.
pub fn gelu_approx(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let dt = x.dtype();
    let half = astype(&MlxArray::from_f32(0.5), dt)?;
    let one = astype(&MlxArray::from_f32(1.0), dt)?;
    let c0 = astype(&MlxArray::from_f32((2.0f32 / std::f32::consts::PI).sqrt()), dt)?;
    let c1 = astype(&MlxArray::from_f32(0.044715), dt)?;
    let x2 = square(x)?;
    let x3 = multiply(&x2, x)?;
    let inner = multiply(&c0, &add(x, &multiply(&c1, &x3)?)?)?;
    let factor = add(&one, &tanh(&inner)?)?;
    multiply(&multiply(&half, x)?, &factor)
}

/// ReLU activation: `max(x, 0)`.
pub fn relu(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let zero = astype(&MlxArray::from_f32(0.0), x.dtype())?;
    maximum(x, &zero)
}

/// Numerically stable softplus: `log(1 + exp(x)) = logaddexp(x, 0)`.
pub fn softplus(x: &MlxArray) -> Result<MlxArray, MlxError> {
    let zero = astype(&MlxArray::from_f32(0.0), x.dtype())?;
    logaddexp(x, &zero)
}

pub fn round(a: &MlxArray, decimals: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_round(&mut res, a.raw(), decimals, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_round") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn clip(
    a: &MlxArray,
    a_min: Option<&MlxArray>,
    a_max: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    let min_raw = a_min.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let max_raw = a_max.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_clip(&mut res, a.raw(), min_raw, max_raw, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_clip") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn nan_to_num(
    a: &MlxArray,
    nan: f32,
    posinf: Option<f32>,
    neginf: Option<f32>,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_nan_to_num(
            &mut res,
            a.raw(),
            nan,
            opt_float(posinf),
            opt_float(neginf),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_nan_to_num") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

binary_op!(add, mlx_add);
binary_op!(subtract, mlx_subtract);
binary_op!(multiply, mlx_multiply);
binary_op!(divide, mlx_divide);
binary_op!(floor_divide, mlx_floor_divide);
binary_op!(remainder, mlx_remainder);
binary_op!(power, mlx_power);
binary_op!(maximum, mlx_maximum);
binary_op!(minimum, mlx_minimum);
binary_op!(logaddexp, mlx_logaddexp);
binary_op!(equal, mlx_equal);
binary_op!(not_equal, mlx_not_equal);
binary_op!(less, mlx_less);
binary_op!(less_equal, mlx_less_equal);
binary_op!(greater, mlx_greater);
binary_op!(greater_equal, mlx_greater_equal);
binary_op!(logical_and, mlx_logical_and);
binary_op!(logical_or, mlx_logical_or);
binary_op!(bitwise_and, mlx_bitwise_and);
binary_op!(bitwise_or, mlx_bitwise_or);
binary_op!(bitwise_xor, mlx_bitwise_xor);
binary_op!(left_shift, mlx_left_shift);
binary_op!(right_shift, mlx_right_shift);

// ============================================================================
// Reductions, softmax, sorting & top-k
// ============================================================================

pub fn sum(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_sum(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_sum") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn sum_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_sum_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_sum_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn sum_axes(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_sum_axes(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            keepdims,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_sum_axes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn mean(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_mean(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_mean") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn mean_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_mean_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_mean_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn mean_axes(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_mean_axes(
            &mut res,
            a.raw(),
            axes.as_ptr(),
            axes.len(),
            keepdims,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_mean_axes") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn var_axis(a: &MlxArray, axis: i32, keepdims: bool, ddof: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_var_axis(&mut res, a.raw(), axis, keepdims, ddof, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_var_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn std_axis(a: &MlxArray, axis: i32, keepdims: bool, ddof: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_std_axis(&mut res, a.raw(), axis, keepdims, ddof, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_std_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn max(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_max(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_max") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn max_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_max_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_max_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn min(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_min(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_min") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn min_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_min_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_min_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn prod_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc =
        unsafe { mlx_sys::mlx_prod_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_prod_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn cumsum(
    a: &MlxArray,
    axis: i32,
    reverse: bool,
    inclusive: bool,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_cumsum(
            &mut res,
            a.raw(),
            axis,
            reverse,
            inclusive,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_cumsum") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn logsumexp_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_logsumexp_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_logsumexp_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn softmax(a: &MlxArray, precise: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_softmax(&mut res, a.raw(), precise, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_softmax") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn softmax_axis(a: &MlxArray, axis: i32, precise: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_softmax_axis(&mut res, a.raw(), axis, precise, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_softmax_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn argmax_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_argmax_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_argmax_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn argmin_axis(a: &MlxArray, axis: i32, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_argmin_axis(&mut res, a.raw(), axis, keepdims, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_argmin_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn argsort(a: &MlxArray) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_argsort(&mut res, a.raw(), default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_argsort") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn argsort_axis(a: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_argsort_axis(&mut res, a.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_argsort_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn sort_axis(a: &MlxArray, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_sort_axis(&mut res, a.raw(), axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_sort_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn argpartition_axis(a: &MlxArray, kth: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_argpartition_axis(&mut res, a.raw(), kth, axis, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_argpartition_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn topk_axis(a: &MlxArray, k: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_topk_axis(&mut res, a.raw(), k, axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_topk_axis") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn all(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_all(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_all") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn any(a: &MlxArray, keepdims: bool) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_any(&mut res, a.raw(), keepdims, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_any") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Matmul, einsum & quantization ops
// ============================================================================

binary_op!(matmul, mlx_matmul);
binary_op!(outer, mlx_outer);
binary_op!(inner, mlx_inner);

pub fn addmm(
    c: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    alpha: f32,
    beta: f32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_addmm(
            &mut res,
            c.raw(),
            a.raw(),
            b.raw(),
            alpha,
            beta,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_addmm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn einsum(subscripts: &str, operands: &[&MlxArray]) -> Result<MlxArray, MlxError> {
    let c_sub = cstring(subscripts, "einsum subscripts")?;
    let vec = RawArrayVec::from_slice(operands);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_einsum(&mut res, c_sub.as_ptr(), vec.raw(), default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "mlx_einsum") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn hadamard_transform(a: &MlxArray, scale: Option<f32>) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_hadamard_transform(
            &mut res,
            a.raw(),
            opt_float(scale),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_hadamard_transform") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Quantizes `w` along its last dimension.
///
/// Returns `(quantized_weight, scales, Option<biases>)`. Affine quantization
/// returns `Some(biases)`, whereas symmetric modes like `mxfp4`, `nvfp4`, and
/// `mxfp8` return `None`.
pub fn quantize(
    w: &MlxArray,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
    quantize_with_global_scale(w, group_size, bits, mode, None)
}

/// Quantizes `w` along its last dimension with an optional `global_scale`
/// (float32 scalar, supported only for `mode == "nvfp4"`; pass `None` for
/// `"affine"`, `"mxfp4"`, and `"mxfp8"`).
pub fn quantize_with_global_scale(
    w: &MlxArray,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
    let c_mode = cstring(mode, "quantize mode")?;
    let gs_raw = global_scale
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let mut out = RawArrayVec::new_empty();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_quantize_with_global_scale(
            out.raw_mut(),
            w.raw(),
            opt_int(group_size),
            opt_int(bits),
            c_mode.as_ptr(),
            gs_raw,
            default_gpu_stream(),
        )
    };
    check_status(rc, "mlx_quantize_with_global_scale")?;
    let mut arrays = out.to_arrays()?;
    match arrays.len() {
        2 => {
            let scales = arrays.pop().unwrap();
            let weight = arrays.pop().unwrap();
            Ok((weight, scales, None))
        }
        3 => {
            let biases = arrays.pop().unwrap();
            let scales = arrays.pop().unwrap();
            let weight = arrays.pop().unwrap();
            Ok((weight, scales, Some(biases)))
        }
        n => Err(MlxError::CApi(format!(
            "mlx_quantize_with_global_scale returned unexpected {n} arrays"
        ))),
    }
}

pub fn dequantize(
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    dtype: Option<Dtype>,
) -> Result<MlxArray, MlxError> {
    dequantize_with_global_scale(w, scales, biases, group_size, bits, mode, None, dtype)
}

/// Dequantizes a matrix produced by [`quantize_with_global_scale`].
/// `global_scale` is only valid for `mode == "nvfp4"`.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_with_global_scale(
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<&MlxArray>,
    dtype: Option<Dtype>,
) -> Result<MlxArray, MlxError> {
    let c_mode = cstring(mode, "dequantize mode")?;
    let biases_raw = biases.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let gs_raw = global_scale
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_dequantize_with_global_scale(
            &mut res,
            w.raw(),
            scales.raw(),
            biases_raw,
            opt_int(group_size),
            opt_int(bits),
            c_mode.as_ptr(),
            gs_raw,
            opt_dtype(dtype),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_dequantize_with_global_scale") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    transpose: bool,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
) -> Result<MlxArray, MlxError> {
    let c_mode = cstring(mode, "quantized_matmul mode")?;
    let biases_raw = biases.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_quantized_matmul(
            &mut res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases_raw,
            transpose,
            opt_int(group_size),
            opt_int(bits),
            c_mode.as_ptr(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_quantized_matmul") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn gather_mm(
    a: &MlxArray,
    b: &MlxArray,
    lhs_indices: Option<&MlxArray>,
    rhs_indices: Option<&MlxArray>,
    sorted_indices: bool,
) -> Result<MlxArray, MlxError> {
    let lhs_raw = lhs_indices
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let rhs_raw = rhs_indices
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_gather_mm(
            &mut res,
            a.raw(),
            b.raw(),
            lhs_raw,
            rhs_raw,
            sorted_indices,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_gather_mm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

#[allow(clippy::too_many_arguments)]
pub fn gather_qmm(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    lhs_indices: Option<&MlxArray>,
    rhs_indices: Option<&MlxArray>,
    transpose: bool,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    sorted_indices: bool,
) -> Result<MlxArray, MlxError> {
    gather_qmm_with_global_scale(
        x,
        w,
        scales,
        biases,
        lhs_indices,
        rhs_indices,
        transpose,
        group_size,
        bits,
        mode,
        None,
        sorted_indices,
    )
}

/// Matrix-level gathered quantized matmul with optional per-expert `global_scale`
/// (float32 `[E]` matching the expert batch dims of `w`; supported only for `mode == "nvfp4"`).
#[allow(clippy::too_many_arguments)]
pub fn gather_qmm_with_global_scale(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    lhs_indices: Option<&MlxArray>,
    rhs_indices: Option<&MlxArray>,
    transpose: bool,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<&MlxArray>,
    sorted_indices: bool,
) -> Result<MlxArray, MlxError> {
    let c_mode = cstring(mode, "gather_qmm mode")?;
    let biases_raw = biases.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let lhs_raw = lhs_indices
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let rhs_raw = rhs_indices
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let gs_raw = global_scale
        .map(MlxArray::raw)
        .unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_gather_qmm_with_global_scale(
            &mut res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases_raw,
            lhs_raw,
            rhs_raw,
            transpose,
            opt_int(group_size),
            opt_int(bits),
            c_mode.as_ptr(),
            gs_raw,
            sorted_indices,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_gather_qmm_with_global_scale") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Convolution ops (NLC / NHWC / NDHWC channels-last MLX layout)
// ============================================================================

pub fn conv1d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv1d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride,
            padding,
            dilation,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv1d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn conv2d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: (i32, i32),
    padding: (i32, i32),
    dilation: (i32, i32),
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv2d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride.0,
            stride.1,
            padding.0,
            padding.1,
            dilation.0,
            dilation.1,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv2d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn conv3d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: (i32, i32, i32),
    padding: (i32, i32, i32),
    dilation: (i32, i32, i32),
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv3d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride.0,
            stride.1,
            stride.2,
            padding.0,
            padding.1,
            padding.2,
            dilation.0,
            dilation.1,
            dilation.2,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv3d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

#[allow(clippy::too_many_arguments)]
pub fn conv_general(
    input: &MlxArray,
    weight: &MlxArray,
    stride: &[i32],
    padding_lo: &[i32],
    padding_hi: &[i32],
    kernel_dilation: &[i32],
    input_dilation: &[i32],
    groups: i32,
    flip: bool,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv_general(
            &mut res,
            input.raw(),
            weight.raw(),
            stride.as_ptr(),
            stride.len(),
            padding_lo.as_ptr(),
            padding_lo.len(),
            padding_hi.as_ptr(),
            padding_hi.len(),
            kernel_dilation.as_ptr(),
            kernel_dilation.len(),
            input_dilation.as_ptr(),
            input_dilation.len(),
            groups,
            flip,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv_general") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn conv_transpose1d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: i32,
    padding: i32,
    dilation: i32,
    output_padding: i32,
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv_transpose1d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv_transpose1d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn conv_transpose2d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: (i32, i32),
    padding: (i32, i32),
    dilation: (i32, i32),
    output_padding: (i32, i32),
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv_transpose2d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride.0,
            stride.1,
            padding.0,
            padding.1,
            dilation.0,
            dilation.1,
            output_padding.0,
            output_padding.1,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv_transpose2d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn conv_transpose3d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: (i32, i32, i32),
    padding: (i32, i32, i32),
    dilation: (i32, i32, i32),
    output_padding: (i32, i32, i32),
    groups: i32,
) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_conv_transpose3d(
            &mut res,
            input.raw(),
            weight.raw(),
            stride.0,
            stride.1,
            stride.2,
            padding.0,
            padding.1,
            padding.2,
            dilation.0,
            dilation.1,
            dilation.2,
            output_padding.0,
            output_padding.1,
            output_padding.2,
            groups,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_conv_transpose3d") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// FFT ops
// ============================================================================

pub fn fft_fft(a: &MlxArray, n: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_fft_fft(&mut res, a.raw(), n, axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_fft_fft") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn fft_ifft(a: &MlxArray, n: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_fft_ifft(&mut res, a.raw(), n, axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_fft_ifft") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn fft_rfft(a: &MlxArray, n: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_fft_rfft(&mut res, a.raw(), n, axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_fft_rfft") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn fft_irfft(a: &MlxArray, n: i32, axis: i32) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_fft_irfft(&mut res, a.raw(), n, axis, default_gpu_stream()) };
    if let Err(e) = check_status(rc, "mlx_fft_irfft") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn fft_rfft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fft_rfft2(
            &mut res,
            a.raw(),
            n.as_ptr(),
            n.len(),
            axes.as_ptr(),
            axes.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_fft_rfft2") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn fft_irfft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_fft_irfft2(
            &mut res,
            a.raw(),
            n.as_ptr(),
            n.len(),
            axes.as_ptr(),
            axes.len(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_fft_irfft2") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Random ops
// ============================================================================

pub fn random_seed(seed: u64) -> Result<(), MlxError> {
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_random_seed(seed) };
    check_status(rc, "mlx_random_seed")
}

pub fn random_key(seed: u64) -> Result<MlxArray, MlxError> {
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe { mlx_sys::mlx_random_key(&mut res, seed) };
    if let Err(e) = check_status(rc, "mlx_random_key") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn random_normal(
    shape: &[i32],
    dtype: Dtype,
    loc: f32,
    scale: f32,
    key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let key_raw = key.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_random_normal(
            &mut res,
            shape.as_ptr(),
            shape.len(),
            dtype.to_mlx(),
            loc,
            scale,
            key_raw,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_random_normal") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn random_uniform(
    low: &MlxArray,
    high: &MlxArray,
    shape: &[i32],
    dtype: Dtype,
    key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let key_raw = key.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_random_uniform(
            &mut res,
            low.raw(),
            high.raw(),
            shape.as_ptr(),
            shape.len(),
            dtype.to_mlx(),
            key_raw,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_random_uniform") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

pub fn random_categorical(
    logits: &MlxArray,
    axis: i32,
    key: Option<&MlxArray>,
) -> Result<MlxArray, MlxError> {
    let key_raw = key.map(MlxArray::raw).unwrap_or_else(MlxArray::null_raw);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::mlx_random_categorical(
            &mut res,
            logits.raw(),
            axis,
            key_raw,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "mlx_random_categorical") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Ergonomic inherent methods on MlxArray
// ============================================================================

impl MlxArray {
    pub fn astype(&self, dtype: Dtype) -> Result<Self, MlxError> {
        astype(self, dtype)
    }

    pub fn contiguous(&self) -> Result<Self, MlxError> {
        contiguous(self, false)
    }

    pub fn reshape(&self, shape: &[i32]) -> Result<Self, MlxError> {
        reshape(self, shape)
    }

    pub fn as_strided(
        &self,
        shape: &[i32],
        strides: &[i64],
        offset: usize,
    ) -> Result<Self, MlxError> {
        as_strided(self, shape, strides, offset)
    }

    pub fn flatten(&self, start_axis: i32, end_axis: i32) -> Result<Self, MlxError> {
        flatten(self, start_axis, end_axis)
    }

    pub fn squeeze_axis(&self, axis: i32) -> Result<Self, MlxError> {
        squeeze_axis(self, axis)
    }

    pub fn expand_dims(&self, axis: i32) -> Result<Self, MlxError> {
        expand_dims(self, axis)
    }

    pub fn transpose(&self) -> Result<Self, MlxError> {
        transpose(self)
    }

    pub fn transpose_axes(&self, axes: &[i32]) -> Result<Self, MlxError> {
        transpose_axes(self, axes)
    }

    pub fn swapaxes(&self, axis1: i32, axis2: i32) -> Result<Self, MlxError> {
        swapaxes(self, axis1, axis2)
    }

    pub fn slice(&self, start: &[i32], stop: &[i32], strides: &[i32]) -> Result<Self, MlxError> {
        slice(self, start, stop, strides)
    }

    pub fn slice_axis(&self, axis: i32, start: i32, stop: i32) -> Result<Self, MlxError> {
        slice_axis(self, axis, start, stop)
    }

    pub fn add(&self, other: &Self) -> Result<Self, MlxError> {
        add(self, other)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, MlxError> {
        subtract(self, other)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, MlxError> {
        multiply(self, other)
    }

    pub fn div(&self, other: &Self) -> Result<Self, MlxError> {
        divide(self, other)
    }

    pub fn matmul(&self, other: &Self) -> Result<Self, MlxError> {
        matmul(self, other)
    }

    pub fn square(&self) -> Result<Self, MlxError> {
        square(self)
    }

    pub fn sqrt(&self) -> Result<Self, MlxError> {
        sqrt(self)
    }

    pub fn rsqrt(&self) -> Result<Self, MlxError> {
        rsqrt(self)
    }

    pub fn exp(&self) -> Result<Self, MlxError> {
        exp(self)
    }

    pub fn neg(&self) -> Result<Self, MlxError> {
        negative(self)
    }

    pub fn abs(&self) -> Result<Self, MlxError> {
        abs(self)
    }

    pub fn sigmoid(&self) -> Result<Self, MlxError> {
        sigmoid(self)
    }

    pub fn silu(&self) -> Result<Self, MlxError> {
        silu(self)
    }

    pub fn gelu(&self) -> Result<Self, MlxError> {
        gelu(self)
    }

    pub fn softmax(&self, axis: i32, precise: bool) -> Result<Self, MlxError> {
        softmax_axis(self, axis, precise)
    }

    pub fn sum_axis(&self, axis: i32, keepdims: bool) -> Result<Self, MlxError> {
        sum_axis(self, axis, keepdims)
    }

    pub fn mean_axis(&self, axis: i32, keepdims: bool) -> Result<Self, MlxError> {
        mean_axis(self, axis, keepdims)
    }

    pub fn max_all(&self) -> Result<Self, MlxError> {
        max(self, false)
    }
}
