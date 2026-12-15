//! Bare runner for development: one script, plain Luau globals. The real runtime is vendor/lune.

use std::path::PathBuf;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> mlua::Result<()> {
    let path = PathBuf::from(std::env::args().nth(1).expect("usage: luaugpu script.luau"));
    luaugpu::prepare();
    let lua = mlua::Lua::new();
    luaugpu::install(&lua)?;
    lua.sandbox(true)?;
    lua.enable_jit(true);
    let source = luaugpu::rewrite(&path, std::fs::read(&path).map_err(mlua::Error::external)?);
    if std::env::var_os("LUAUGPU_DUMP").is_some() {
        eprintln!("{}", String::from_utf8_lossy(&source));
    }
    let result = lua.load(source).set_name(format!("@{}", path.display())).exec();
    luaugpu::report();
    result
}
