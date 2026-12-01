//! Coverage for the two parses `build.rs` does: the MLX version and the
//! mlx-c C API.
//!
//! The helpers are `include!`d from the same file the build script includes: a
//! build script cannot be imported. The first parse decides what the runtime
//! version-skew warning compares the loaded library against; the second decides
//! which SDPA argument list is compiled.
//!
//! The MLX / mlx-c **pin** is not checked in a build script and is not covered
//! here — see `crates/rmlx-mlx/src/pin_tests.rs`.

include!("../build_support.rs");

#[test]
fn mlx_version_comes_from_the_header_macros() {
    let header = "#pragma once\n\
                  #define MLX_VERSION_MAJOR 0\n\
                  #define MLX_VERSION_MINOR 31\n\
                  #define MLX_VERSION_PATCH 2\n";
    assert_eq!(read_mlx_version(header), "0.31.2");
}

#[test]
fn mlx_version_degrades_to_unknown() {
    // An unreadable header means "cannot verify", not "mismatch" — the skew
    // warning keys off this string to stay quiet rather than warn wrongly.
    assert_eq!(read_mlx_version(""), "unknown");
    assert_eq!(read_mlx_version("#define MLX_VERSION_MAJOR 0\n"), "unknown");
    assert_eq!(
        read_mlx_version("#define MLX_VERSION_MAJOR 0\n#define MLX_VERSION_MINOR 31\n"),
        "unknown"
    );
}

fn sdpa_bindings(extra: &str, marker: bool, window: bool) -> String {
    let marker = if marker {
        "    pub fn mlx_compile_cache_new() -> mlx_compile_cache;\n"
    } else {
        ""
    };
    let window = if window {
        "    pub fn mlx_fast_sdpa_window_size_abi() -> i32;\n"
    } else {
        ""
    };
    format!(
        "extern \"C\" {{\n{marker}{window}    pub fn mlx_fast_scaled_dot_product_attention(\n        \
         res: *mut mlx_array,\n        queries: mlx_array,\n        keys: mlx_array,\n        \
         values: mlx_array,\n        scale: f32,\n        \
         mask_mode: *const ::std::os::raw::c_char,\n        mask_arr: mlx_array,\n        \
         sinks: mlx_array,\n{extra}        s: mlx_stream,\n    ) -> ::std::os::raw::c_int;\n}}\n"
    )
}

#[test]
fn supported_abis_are_distinguished_by_arity_and_markers() {
    assert_eq!(sdpa_api(&sdpa_bindings("", false, false)), Ok(6));
    assert_eq!(sdpa_api(&sdpa_bindings("force_fused: bool,\n", true, false)), Ok(7));
    assert_eq!(sdpa_api(&sdpa_bindings("window_size: i32,\nforce_fused: bool,\n", true, true)), Ok(8));
}

#[test]
fn unknown_abis_are_rejected() {
    for (extra, marker, window) in [
        ("force_fused: bool,\n", false, false),
        ("", true, false),
        ("window_size: i32,\nforce_fused: bool,\n", true, false),
        ("force_fused: bool,\n", true, true),
        ("window_size: i32,\nforce_fused: bool,\n", false, true),
    ] {
        assert!(sdpa_api(&sdpa_bindings(extra, marker, window)).is_err());
    }
    assert!(sdpa_api("pub fn mlx_array_new() -> mlx_array;").is_err());
}
