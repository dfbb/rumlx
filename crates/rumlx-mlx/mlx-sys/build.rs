use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_clang_runtime_dir() -> PathBuf {
    let output = Command::new("xcrun")
        .args(["clang", "--print-runtime-dir"])
        .output()
        .expect("Failed to execute `xcrun clang --print-runtime-dir`");
    assert!(
        output.status.success(),
        "`xcrun clang --print-runtime-dir` failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = String::from_utf8(output.stdout)
        .expect("non-UTF8 output from xcrun clang --print-runtime-dir");
    let dir = PathBuf::from(raw.trim());
    assert!(
        dir.join("libclang_rt.osx.a").exists(),
        "libclang_rt.osx.a not found under {}",
        dir.display()
    );
    dir
}

fn find_file_recursive(root: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.file_name().is_some_and(|n| n == target_name) {
            return Some(path);
        }
        if path.is_dir()
            && let Some(found) = find_file_recursive(&path, target_name)
        {
            return Some(found);
        }
    }
    None
}

fn emit_rerun_for_dir(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            emit_rerun_for_dir(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn compile_metal_dir_to_metallib(
    src_dir: &Path,
    common_inc_dir: &Path,
    air_dir: &Path,
    metallib_out: &Path,
    std_flag: &str,
    min_macos: &str,
    label: &str,
) {
    fs::create_dir_all(air_dir).expect("Failed to create air output directory");

    let mut metal_files: Vec<PathBuf> = fs::read_dir(src_dir)
        .unwrap_or_else(|e| panic!("Failed to read metal dir {}: {e}", src_dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "metal"))
        .collect();
    metal_files.sort();
    assert!(
        !metal_files.is_empty(),
        "No .metal files found in {} for {label}",
        src_dir.display()
    );

    let inc_s = src_dir.to_str().expect("valid utf8 metal include dir");
    let common_inc_s = common_inc_dir
        .to_str()
        .expect("valid utf8 metal common include dir");
    let min_flag = format!("-mmacosx-version-min={min_macos}");
    let mut air_paths = Vec::with_capacity(metal_files.len());

    for src in &metal_files {
        let stem = src
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid utf8 metal filename");
        let air = air_dir.join(format!("{stem}.air"));
        let status = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                std_flag,
                &min_flag,
                "-O2",
                "-fno-fast-math",
                "-I",
                inc_s,
                "-I",
                common_inc_s,
                "-c",
                src.to_str().expect("valid utf8 metal src path"),
                "-o",
                air.to_str().expect("valid utf8 air output path"),
            ])
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke xcrun metal for {}: {e}", src.display()));
        assert!(
            status.success(),
            "xcrun metal ({std_flag} {min_flag}) failed on {}",
            src.display()
        );
        air_paths.push(air);
    }

    let mut link_args: Vec<String> = vec!["-sdk".into(), "macosx".into(), "metallib".into()];
    for air in &air_paths {
        link_args.push(air.to_string_lossy().into_owned());
    }
    link_args.push("-o".into());
    link_args.push(metallib_out.to_string_lossy().into_owned());

    let status = Command::new("xcrun")
        .args(&link_args)
        .status()
        .unwrap_or_else(|e| panic!("Failed to invoke xcrun metallib for {label}: {e}"));
    assert!(
        status.success(),
        "xcrun metallib link failed for {label} ({})",
        metallib_out.display()
    );
}

fn build_mlx_from_source(out_dir: &Path, deployment_target: &str) -> PathBuf {
    let build_dir = out_dir.join("cmake-build");
    fs::create_dir_all(&build_dir).expect("Failed to create cmake build dir");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_dir = manifest_dir
        .join("csrc/mlx-c")
        .canonicalize()
        .expect("csrc/mlx-c must exist");

    // Enable Metal JIT by default so MLX compiles its base `mlx.metallib` for
    // macOS 15.0+ (M1–M6 compatible) while keeping all Metal 4 NAX kernels
    // active (not `MLX_METAL_NO_NAX`) on M5/M6 macOS 26.2+ via runtime
    // `__builtin_available(macOS 26.2, *)` and our decoupled NAX CMake patch.
    let metal_jit = env::var("RUMLX_MLX_METAL_JIT").unwrap_or_else(|_| "ON".to_string());

    let cmake_args = vec![
        format!("-S{}", src_dir.display()),
        format!("-B{}", build_dir.display()),
        "-DCMAKE_BUILD_TYPE=Release".to_string(),
        "-DBUILD_SHARED_LIBS=OFF".to_string(),
        "-DMLX_C_BUILD_EXAMPLES=OFF".to_string(),
        "-DMLX_BUILD_METAL=ON".to_string(),
        format!("-DMLX_METAL_JIT={metal_jit}"),
        "-DMLX_BUILD_ACCELERATE=ON".to_string(),
        "-DMLX_BUILD_TESTS=OFF".to_string(),
        "-DMLX_BUILD_EXAMPLES=OFF".to_string(),
        "-DMLX_BUILD_BENCHMARKS=OFF".to_string(),
        "-DMLX_BUILD_PYTHON_BINDINGS=OFF".to_string(),
        "-DMLX_BUILD_GGUF=OFF".to_string(),
        format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}"),
    ];

    let status = Command::new("cmake")
        .args(&cmake_args)
        .env("MACOSX_DEPLOYMENT_TARGET", deployment_target)
        .status()
        .expect("Failed to run cmake configure");
    assert!(status.success(), "CMake configure for mlx-c failed");

    let jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let status = Command::new("cmake")
        .args([
            "--build",
            &build_dir.to_string_lossy(),
            "--target",
            "mlxc",
            "--config",
            "Release",
            "-j",
            &jobs.to_string(),
        ])
        .env("MACOSX_DEPLOYMENT_TARGET", deployment_target)
        .status()
        .expect("Failed to run cmake build");
    assert!(status.success(), "CMake build for mlxc failed");

    // Locate static archives and mlx.metallib
    let libmlxc = find_file_recursive(&build_dir, "libmlxc.a")
        .expect("libmlxc.a not produced by CMake build");
    let libmlx =
        find_file_recursive(&build_dir, "libmlx.a").expect("libmlx.a not produced by CMake build");
    let metallib = find_file_recursive(&build_dir, "mlx.metallib")
        .expect("mlx.metallib not produced by CMake build");

    println!(
        "cargo:rustc-link-search=native={}",
        libmlxc.parent().unwrap().display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        libmlx.parent().unwrap().display()
    );
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");

    if let Some(libgguf) = find_file_recursive(&build_dir, "libgguflib.a") {
        println!(
            "cargo:rustc-link-search=native={}",
            libgguf.parent().unwrap().display()
        );
        println!("cargo:rustc-link-lib=static=gguflib");
    }

    metallib
}

fn generate_bindings(out_dir: &Path) {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let include_root = manifest_dir.join("csrc/mlx-c");
    let csrc_root = manifest_dir.join("csrc");

    let bindings = bindgen::Builder::default()
        .header(include_root.join("mlx/c/mlx.h").to_string_lossy())
        .header(csrc_root.join("rumlx_primitives.h").to_string_lossy())
        .clang_arg(format!("-I{}", include_root.display()))
        .clang_arg(format!("-I{}", csrc_root.display()))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_.*")
        .allowlist_function("rumlx_prim_.*")
        .allowlist_function("rumlx_primitives_.*")
        .allowlist_function("rumlx_array_id")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .generate()
        .expect("Unable to generate mlx-c and rumlx_primitives bindings");

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("Couldn't write bindings.rs");
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let metal_common_dir = manifest_dir.join("metal/common");
    let metal_base_dir = manifest_dir.join("metal/base");
    let metal_nax_dir = manifest_dir.join("metal/nax");
    let metal_nax_jit_dir = manifest_dir.join("metal/nax_jit_src");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/metallib_shim.cpp");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives.h");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives_common.h");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives_core.cpp");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives_llm_ops.cpp");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives_oqh_trellis.cpp");
    println!("cargo:rerun-if-changed=csrc/rumlx_primitives_models.cpp");
    println!("cargo:rerun-if-changed=csrc/patch_mlx_nax.cmake");
    println!("cargo:rerun-if-changed=csrc/mlx-c/CMakeLists.txt");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/mlx.h");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/compile.cpp");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/fast.h");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/fast.cpp");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/ops.h");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/ops.cpp");
    emit_rerun_for_dir(&metal_common_dir);
    emit_rerun_for_dir(&metal_base_dir);
    emit_rerun_for_dir(&metal_nax_dir);
    emit_rerun_for_dir(&metal_nax_jit_dir);
    println!("cargo:rerun-if-env-changed=MLX_MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=RUMLX_MLX_METAL_JIT");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    assert_eq!(
        target_os, "macos",
        "mlx-sys only supports macOS Apple Silicon targets"
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let deployment_target = env::var("MLX_MACOSX_DEPLOYMENT_TARGET")
        .or_else(|_| env::var("MACOSX_DEPLOYMENT_TARGET"))
        .unwrap_or_else(|_| "15.0".to_string());

    let metallib_path = build_mlx_from_source(&out_dir, &deployment_target);

    // Offline-compile rumlx custom MLX Metal libraries:
    // 1. `rumlx_mlx_base.metallib`: Metal 3.2 / macOS 15.0 (universal M1–M6)
    // 2. `rumlx_mlx_nax.metallib`: Metal 4.0 / macOS 26.2 (M5/M6 plural execution_simdgroups<N>)
    let base_metallib_path = out_dir.join("rumlx_mlx_base.metallib");
    compile_metal_dir_to_metallib(
        &metal_base_dir,
        &metal_common_dir,
        &out_dir.join("metal-air-base"),
        &base_metallib_path,
        "-std=metal3.2",
        "15.0",
        "rumlx_mlx_base.metallib",
    );

    let nax_metallib_path = out_dir.join("rumlx_mlx_nax.metallib");
    compile_metal_dir_to_metallib(
        &metal_nax_dir,
        &metal_common_dir,
        &out_dir.join("metal-air-nax"),
        &nax_metallib_path,
        "-std=metal4.0",
        "26.2",
        "rumlx_mlx_nax.metallib",
    );

    // Explicitly link clang_rt.osx so `__builtin_available(macOS 26.2, *)`
    // (`___isPlatformVersionAtLeast`) links cleanly at deployment_target=15.0
    // while keeping Metal 4 + NAX enabled.
    let clang_rt_dir = resolve_clang_runtime_dir();
    println!("cargo:rustc-link-search=native={}", clang_rt_dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");

    // macOS system libraries & frameworks required by MLX v0.32.5
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=QuartzCore");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=framework=IOKit");

    // Export metallib paths for compile-time embedding inside `mlx-sys/src/lib.rs`
    println!(
        "cargo:rustc-env=RUMLX_MLX_METALLIB_PATH={}",
        metallib_path.display()
    );
    println!(
        "cargo:rustc-env=RUMLX_MLX_BASE_METALLIB_PATH={}",
        base_metallib_path.display()
    );
    println!(
        "cargo:rustc-env=RUMLX_MLX_NAX_METALLIB_PATH={}",
        nax_metallib_path.display()
    );

    generate_bindings(&out_dir);
}
