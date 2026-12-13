use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_xcrun(args: &[&str], context: &str) {
    let status = Command::new("xcrun")
        .args(args)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke xcrun ({context}): {e}"));
    if !status.success() {
        panic!("xcrun {context} failed with status {status}");
    }
}

fn compile_metal_to_air(
    src: &Path,
    air_out: &Path,
    include_dir: &Path,
    std_flag: &str,
    min_macos: &str,
) {
    let src_s = src.to_str().expect("valid utf8 metal source path");
    let out_s = air_out.to_str().expect("valid utf8 air output path");
    let inc_s = include_dir.to_str().expect("valid utf8 include dir");
    let min_flag = format!("-mmacosx-version-min={min_macos}");
    run_xcrun(
        &[
            "-sdk",
            "macosx",
            "metal",
            std_flag,
            &min_flag,
            "-O2",
            "-fno-fast-math",
            "-I",
            inc_s,
            "-c",
            src_s,
            "-o",
            out_s,
        ],
        &format!("metal compile {src_s} ({std_flag})"),
    );
}

fn link_metallib(airs: &[&Path], metallib_out: &Path, label: &str) {
    let mut args: Vec<&str> = vec!["-sdk", "macosx", "metallib"];
    for air in airs {
        args.push(air.to_str().expect("valid utf8 air path"));
    }
    args.push("-o");
    args.push(metallib_out.to_str().expect("valid utf8 metallib path"));
    run_xcrun(&args, &format!("metallib link {label}"));
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for path in [
        "objc/metal_bridge.h",
        "objc/metal_bridge.m",
        "objc/media_bridge.h",
        "objc/media_bridge.m",
        "kernels/params.h",
        "kernels/nax.h",
        "kernels/gemm_nax.metal",
        "kernels/gemm_nax_reg.metal",
        "kernels/fused_dit_nax.metal",
        "kernels/attn_nax.metal",
        "kernels/vsa_attn.metal",
        "kernels/ops_vae.metal",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set"));
    let kernels_dir = manifest_dir.join("kernels");

    // Bundle self-contained Metal 4.0 register-fragment source (`params.h` + `nax.h` +
    // `gemm_nax_reg.metal` + `attn_nax.metal`) for live device-targeted `newLibraryWithSource:`
    // compilation (avoids Xcode offline-AIR `execution_simdgroup` cooperative-tensor bug and
    // specializes `RUMLX_FRAG_PAIRS` dynamically for M1-M4 vs M5/M6).
    let nax_reg_src_path = out_dir.join("rumlx_nax_reg.metal");
    {
        let mut combined = String::with_capacity(64 * 1024);
        for (idx, file) in [
            "params.h",
            "nax.h",
            "gemm_nax_reg.metal",
            "attn_nax.metal",
        ]
        .iter()
        .enumerate()
        {
            let content = std::fs::read_to_string(kernels_dir.join(file))
                .unwrap_or_else(|e| panic!("failed to read kernels/{file}: {e}"));
            if idx > 0 {
                combined.push('\n');
            }
            for line in content.lines() {
                let trimmed = line.trim();
                if idx >= 2
                    && (trimmed == "#include \"params.h\""
                        || trimmed == "#include \"nax.h\""
                        || trimmed == "#include <metal_stdlib>"
                        || trimmed == "#include <metal_tensor>"
                        || trimmed == "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"
                        || trimmed == "using namespace metal;"
                        || trimmed == "using namespace mpp::tensor_ops;")
                {
                    continue;
                }
                combined.push_str(line);
                combined.push('\n');
            }
        }
        std::fs::write(&nax_reg_src_path, combined).expect("write bundled rumlx_nax_reg.metal");
    }
    println!(
        "cargo:rustc-env=RUMLX_NAX_REG_SOURCE_PATH={}",
        nax_reg_src_path.display()
    );

    if target_os != "macos" {
        // Provide empty placeholder metallibs on non-macOS hosts so host-side
        // `cargo metadata` / static analysis does not fail; actual compilation
        // and execution target Apple Silicon macOS.
        let base_path = out_dir.join("rumlx_base.metallib");
        let nax_path = out_dir.join("rumlx_nax.metallib");
        std::fs::write(&base_path, b"").expect("write placeholder base metallib");
        std::fs::write(&nax_path, b"").expect("write placeholder nax metallib");
        println!(
            "cargo:rustc-env=RUMLX_BASE_METALLIB_PATH={}",
            base_path.display()
        );
        println!(
            "cargo:rustc-env=RUMLX_NAX_METALLIB_PATH={}",
            nax_path.display()
        );
        return;
    }

    let objc_dir = manifest_dir.join("objc");

    // 1. Compile Objective-C Metal & AVFoundation media bridges via `cc` (zero Swift toolchain).
    cc::Build::new()
        .file(objc_dir.join("metal_bridge.m"))
        .file(objc_dir.join("media_bridge.m"))
        .include(&objc_dir)
        .include(&kernels_dir)
        .flag("-fobjc-arc")
        .flag("-O3")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter")
        .compile("rumlx_metal_bridge");

    // 2. Link required macOS system frameworks.
    for framework in [
        "Foundation",
        "Metal",
        "MetalPerformanceShaders",
        "MetalPerformanceShadersGraph",
        "Accelerate",
        "AVFoundation",
        "CoreMedia",
        "CoreVideo",
        "VideoToolbox",
        "AudioToolbox",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }

    // 3. Resolve clang runtime dir and link static `clang_rt.osx` so
    //    `@available(macOS 26.0, *)` (`___isPlatformVersionAtLeast`) links cleanly
    //    with `-mmacosx-version-min=15.0`.
    let rt_output = Command::new("xcrun")
        .args(["clang", "--print-runtime-dir"])
        .output()
        .expect("failed to execute `xcrun clang --print-runtime-dir`");
    if !rt_output.status.success() {
        panic!(
            "`xcrun clang --print-runtime-dir` failed: {}",
            String::from_utf8_lossy(&rt_output.stderr)
        );
    }
    let rt_dir = String::from_utf8(rt_output.stdout)
        .expect("clang runtime dir is utf-8")
        .trim()
        .to_string();
    assert!(!rt_dir.is_empty(), "empty clang runtime dir");
    println!("cargo:rustc-link-search=native={rt_dir}");
    println!("cargo:rustc-link-lib=static=clang_rt.osx");

    // 4. Compile TWO independent embedded metallibs:
    //    (a) `rumlx_base.metallib`: Metal 3.1 / macOS 15.0 (compatible with all M1-M6 Macs)
    let vsa_air = out_dir.join("vsa_attn.air");
    let ops_air = out_dir.join("ops_vae.air");
    compile_metal_to_air(
        &kernels_dir.join("vsa_attn.metal"),
        &vsa_air,
        &kernels_dir,
        "-std=metal3.1",
        "15.0",
    );
    compile_metal_to_air(
        &kernels_dir.join("ops_vae.metal"),
        &ops_air,
        &kernels_dir,
        "-std=metal3.1",
        "15.0",
    );
    let base_metallib = out_dir.join("rumlx_base.metallib");
    link_metallib(&[&vsa_air, &ops_air], &base_metallib, "rumlx_base.metallib");

    //    (b) `rumlx_nax.metallib`: Metal 4.0 / macOS 26.0 (loaded ONLY when `has_metal4_nax == true`).
    //        Contains threadgroup cooperative-tensor kernels (`gemm_nax.metal`, `fused_dit_nax.metal`);
    //        register-fragment `execution_simdgroup` kernels (`gemm_nax_reg.metal`, `attn_nax.metal`)
    //        are compiled online via `newLibraryWithSource:` for exact device layout targeting.
    let nax_air = out_dir.join("gemm_nax.air");
    let fused_dit_air = out_dir.join("fused_dit_nax.air");
    compile_metal_to_air(
        &kernels_dir.join("gemm_nax.metal"),
        &nax_air,
        &kernels_dir,
        "-std=metal4.0",
        "26.0",
    );
    compile_metal_to_air(
        &kernels_dir.join("fused_dit_nax.metal"),
        &fused_dit_air,
        &kernels_dir,
        "-std=metal4.0",
        "26.0",
    );
    let nax_metallib = out_dir.join("rumlx_nax.metallib");
    link_metallib(
        &[&nax_air, &fused_dit_air],
        &nax_metallib,
        "rumlx_nax.metallib",
    );

    println!(
        "cargo:rustc-env=RUMLX_BASE_METALLIB_PATH={}",
        base_metallib.display()
    );
    println!(
        "cargo:rustc-env=RUMLX_NAX_METALLIB_PATH={}",
        nax_metallib.display()
    );
}
