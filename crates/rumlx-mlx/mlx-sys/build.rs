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
    // `__builtin_available(macOS 26.2, *)`.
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

    let bindings = bindgen::Builder::default()
        .header(include_root.join("mlx/c/mlx.h").to_string_lossy())
        .clang_arg(format!("-I{}", include_root.display()))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_.*")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .generate()
        .expect("Unable to generate mlx-c bindings");

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("Couldn't write bindings.rs");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/metallib_shim.cpp");
    println!("cargo:rerun-if-changed=csrc/mlx-c/CMakeLists.txt");
    println!("cargo:rerun-if-changed=csrc/mlx-c/mlx/c/mlx.h");
    println!("cargo:rerun-if-env-changed=MLX_MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=RUMLX_MLX_METAL_JIT");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    assert_eq!(
        target_os, "macos",
        "mlx-sys only supports macOS Apple Silicon targets"
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let deployment_target =
        env::var("MLX_MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".to_string());

    let metallib_path = build_mlx_from_source(&out_dir, &deployment_target);

    // Explicitly link clang_rt.osx so `__builtin_available(macOS 26.2, *)`
    // (`___isPlatformVersionAtLeast`) links cleanly at deployment_target=15.0
    // while keeping Metal 4 + NAX enabled.
    let clang_rt_dir = resolve_clang_runtime_dir();
    println!("cargo:rustc-link-search=native={}", clang_rt_dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");

    // macOS system libraries & frameworks required by MLX
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=QuartzCore");
    println!("cargo:rustc-link-lib=framework=Accelerate");

    // Export metallib path for compile-time embedding inside `mlx-sys/src/lib.rs`
    println!(
        "cargo:rustc-env=RUMLX_MLX_METALLIB_PATH={}",
        metallib_path.display()
    );

    generate_bindings(&out_dir);
}
