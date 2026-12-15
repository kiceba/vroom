//! `--@gpu` loops: Luau loops that run on an NVIDIA GPU.

mod compile;
mod cuda;
mod memory;
mod profile;
mod runtime;
mod trace;
mod vectors;

pub use runtime::rewrite;

/// Vroom's version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A setting from the environment: `VROOM` + `suffix`, or the older name `LUAUGPU` + `suffix`.
pub fn setting(suffix: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("VROOM{suffix}")).or_else(|_| std::env::var(format!("LUAUGPU{suffix}")))
}

/// Where `vroom setup` puts NVIDIA's files: `VROOM_HOME`, or `%LOCALAPPDATA%\vroom`.
pub fn home() -> std::path::PathBuf {
    if let Some(home) = std::env::var_os("VROOM_HOME") {
        return home.into();
    }
    let base = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("vroom")
}

/// The OptiX headers, which ray tracing compiles against when it starts: `VROOM_OPTIX`, then
/// `home()/optix-dev/include`, then `references/optix-dev/include` of this repository.
pub fn optix_include() -> Option<std::path::PathBuf> {
    let candidates = [
        setting_os("_OPTIX").map(std::path::PathBuf::from),
        Some(home().join("optix-dev/include")),
        Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("references/optix-dev/include")),
    ];
    candidates.into_iter().flatten().find(|dir| dir.join("optix.h").exists())
}

/// Starts CUDA and compiles a small kernel: the GPU, its driver and NVRTC all work.
pub fn check_gpu() -> anyhow::Result<()> {
    runtime::start()?;
    memory::CUDA
        .get()
        .ok_or_else(|| anyhow::anyhow!("CUDA did not start"))?
        .compile("extern \"C\" __global__ void vroom_check(float* x) { x[0] = 1.0f; }", &[], false)?;
    Ok(())
}

/// Like [`setting`], without requiring the value to be Unicode.
pub fn setting_os(suffix: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(format!("VROOM{suffix}")).or_else(|| std::env::var_os(format!("LUAUGPU{suffix}")))
}

/// Takes over big Luau allocations. Must come before the first `Lua` is made.
pub fn prepare() {
    if crate::setting("").is_ok_and(|v| v == "off" || v == "0") {
        return;
    }
    mlua::BIG_BLOCKS
        .set(mlua::BigBlocks { size: memory::BIG, allocate: memory::allocate, release: memory::release })
        .ok();
}

/// Adds the globals that rewritten scripts call. Must come before `Lua::sandbox`.
pub fn install(lua: &mlua::Lua) -> mlua::Result<()> {
    let call = unsafe { lua.create_c_function(runtime::gpu_call)? };
    lua.globals().set("__gpu", call)?;
    let share = unsafe { lua.create_c_function(runtime::share_call)? };
    lua.globals().set("__gpu_share", share)?;
    trace::install(lua)?;
    vectors::install(lua)?;
    // Inlining, and native code that knows the annotated types: Lune compiles with neither.
    if crate::setting_os("_PLAIN_COMPILER").is_none() {
        lua.set_compiler(
            mlua::chunk::Compiler::new()
                .set_optimization_level(2)
                .set_debug_level(1)
                .set_type_info_level(1)
                .set_vector_type("Vector3"),
        );
    }
    profile::start(lua)
}

/// Gives a script that is about to run Vector2 and Vector3, unless it or a module it requires sets
/// its own: Luau binds globals when it loads a script, so a later one would go unnoticed.
pub fn begin(lua: &mlua::Lua, script: Option<&std::path::Path>) -> mlua::Result<()> {
    if script.is_some_and(runtime::sets_vectors) { Ok(()) } else { vectors::globals(lua) }
}

/// What the loops and the profiler saw, on stderr, when asked for (VROOM_STATS, VROOM_PROFILE).
pub fn report() {
    runtime::report();
    profile::report();
}
