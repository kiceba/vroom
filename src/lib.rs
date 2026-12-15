//! `--@gpu` loops: Luau loops that run on an NVIDIA GPU.

mod compile;
mod cuda;
mod memory;
mod profile;
mod runtime;
mod trace;
mod vectors;

pub use runtime::rewrite;

/// Takes over big Luau allocations. Must come before the first `Lua` is made.
pub fn prepare() {
    if std::env::var("LUAUGPU").is_ok_and(|v| v == "off" || v == "0") {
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
    if std::env::var_os("LUAUGPU_PLAIN_COMPILER").is_none() {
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

/// What the loops and the profiler saw, on stderr, when asked for (LUAUGPU_STATS, LUAUGPU_PROFILE).
pub fn report() {
    runtime::report();
    profile::report();
}
