//! Runs marked loops: rewrites a script's source so each `--@gpu` loop first asks `__gpu` to run
//! it, and keeps the original loop as the fallback when the GPU cannot or should not.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CString, c_int};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use mlua::ffi::{self, lua_State};

use crate::compile::{self, Module, Outside, Shared, Site, Total, TotalKind, Ty};
use crate::cuda::{Arg, Cuda};
use crate::memory;

/// Below this many iterations a loop whose plain Luau speed is not known yet runs as Luau.
const FIRST_GPU_COUNT: f64 = 32768.0;
/// An async loop is waited for this often first, to learn how long it takes.
const TIMED: u32 = 2;
/// Where a kernel says what went wrong: eight whole numbers, see `OutOfBounds` and `Race`.
const REPORT: usize = 64;

/// Widths of the loop variables and kinds of the captures a kernel was made for.
type Key = (Vec<u8>, Vec<Ty>);

struct Built {
    function: usize,
    writes: Vec<bool>,
    slots: Vec<(usize, usize)>,
}

#[derive(Default)]
struct Stats {
    gpu_calls: u32,
    luau_calls: u32,
    gpu: Duration,
    kernel: Duration,
    compile: Duration,
    luau: Duration,
    /// Seconds per unit of work (see `work`), from the last run.
    luau_rate: Option<f64>,
    kernel_rate: Option<f64>,
    /// The last run spent most of its time putting sums together: Luau may be faster.
    doubtful: bool,
    reason: Option<String>,
}

struct Entry {
    site: Site,
    kernels: HashMap<Key, Option<Rc<Built>>>,
    stats: Stats,
    luau_start: Option<(Instant, f64)>,
    /// Found at the first run.
    wants: Option<Rc<Wants>>,
    /// The report of an async loop.
    report: u64,
}

/// What a loop needs from outside.
struct Wants {
    /// Per capture: the fields to follow.
    captures: Vec<Vec<CString>>,
    /// Where the helpers' values come from (see `State::sources`) and the fields to follow.
    shared: Vec<(usize, Vec<CString>)>,
    values: Vec<Shared>,
}

/// A top-level value, which a function of its module gives.
struct Source {
    name: String,
    module: PathBuf,
    /// A registry reference to the function, once the module runs.
    function: Option<c_int>,
}

struct State {
    entries: Vec<Entry>,
    modules: HashMap<PathBuf, Rc<Module>>,
    /// Free device blocks by size.
    pool: HashMap<usize, Vec<u64>>,
    error_flag: u64,
    sources: Vec<Source>,
    /// Async loops whose reports have not been read.
    running: Vec<usize>,
    check_reads: usize,
    reduce: usize,
    mode: Mode,
    verbose: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Auto,
    Off,
    /// Always the GPU, whatever the cost model says.
    Force,
    /// Force, and look for iterations that depend on each other.
    Check,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with_borrow_mut(|state| f(state.get_or_insert_with(State::new)))
}

fn cuda() -> &'static Cuda {
    memory::CUDA.get().unwrap()
}

impl State {
    fn new() -> Self {
        let mode = match std::env::var("LUAUGPU").as_deref() {
            Ok("off" | "0") => Mode::Off,
            Ok("force") => Mode::Force,
            Ok("check") => Mode::Check,
            _ => Mode::Auto,
        };
        State {
            entries: vec![],
            modules: HashMap::new(),
            pool: HashMap::new(),
            error_flag: 0,
            sources: vec![],
            running: vec![],
            check_reads: 0,
            reduce: 0,
            mode,
            verbose: std::env::var_os("LUAUGPU_STATS").is_some(),
        }
    }

    /// Starts CUDA at the first use. A machine without it runs everything as Luau.
    fn start(&mut self) -> Result<()> {
        if self.error_flag == 0 {
            if memory::CUDA.get().is_none() {
                memory::CUDA.set(Cuda::new()?).ok();
            }
            let cuda = cuda();
            cuda.bind()?;
            self.error_flag = cuda.alloc(REPORT)?;
            cuda.zero(self.error_flag, REPORT)?;
        }
        Ok(())
    }

    fn take(&mut self, size: usize) -> Result<(u64, usize)> {
        let class = size.max(256).next_power_of_two();
        if let Some(ptr) = self.pool.get_mut(&class).and_then(Vec::pop) {
            return Ok((ptr, class));
        }
        let cuda = cuda();
        match cuda.alloc(class) {
            Ok(ptr) => Ok((ptr, class)),
            Err(_) => {
                // Out of memory: give back what is idle, then try once more.
                cuda.wait()?;
                for ptr in self.pool.drain().flat_map(|(_, list)| list) {
                    cuda.free(ptr)?;
                }
                Ok((cuda.alloc(class)?, class))
            }
        }
    }
}

impl State {
    /// The number of a top-level value.
    fn source(&mut self, module: &Path, name: &str) -> usize {
        let found = self.sources.iter().position(|s| s.name == name && s.module == module);
        found.unwrap_or_else(|| {
            self.sources.push(Source { name: name.into(), module: module.into(), function: None });
            self.sources.len() - 1
        })
    }

    fn lend(&mut self, data: *mut u8, size: usize, writes: bool, fresh: bool) -> Result<Lent> {
        if let Some(device) = memory::to_device(data, size, writes, fresh)? {
            return Ok(Lent { data, size, writes, device, class: 0 });
        }
        let (device, class) = self.take(size)?;
        if !fresh {
            unsafe { cuda().upload(device, data, size)? };
        }
        Ok(Lent { data, size, writes, device, class })
    }

    fn settle(&mut self, lent: Lent) -> Result<()> {
        if lent.class == 0 {
            if lent.writes {
                memory::written(lent.data);
            }
            return Ok(());
        }
        if lent.writes {
            unsafe { cuda().download(lent.data, lent.device, lent.size)? };
        }
        self.pool.entry(lent.class).or_default().push(lent.device);
        Ok(())
    }
}

/// The real path, without the `\\?\` Windows puts in front.
fn absolute(path: &Path) -> PathBuf {
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    match path.to_string_lossy().strip_prefix(r"\\?\") {
        Some(plain) => plain.into(),
        None => path,
    }
}

/// The file a require names.
fn locate(from: &Path, request: &str) -> Result<PathBuf> {
    let folder = from.parent().unwrap_or(Path::new("."));
    let is_init = from.file_stem().is_some_and(|stem| stem == "init");
    let target = if let Some(rest) = request.strip_prefix("@self/") {
        folder.join(rest)
    } else if request.starts_with("./") || request.starts_with("../") {
        // `./` in an init file means beside its folder.
        let base = if is_init { folder.parent().unwrap_or(Path::new(".")) } else { folder };
        base.join(request)
    } else {
        bail!("cannot follow require(\"{request}\")");
    };
    for candidate in [
        target.with_file_name(format!("{}.luau", target.file_name().unwrap_or_default().to_string_lossy())),
        target.with_file_name(format!("{}.lua", target.file_name().unwrap_or_default().to_string_lossy())),
        target.join("init.luau"),
        target.join("init.lua"),
    ] {
        if candidate.is_file() {
            return Ok(absolute(&candidate));
        }
    }
    bail!("require(\"{request}\") was not found from {}", from.display())
}

/// Whether a script, or a module it requires, sets the global Vector2 or Vector3.
pub fn sets_vectors(script: &Path) -> bool {
    let mut files = vec![absolute(script)];
    let mut next = 0;
    while let Some(path) = files.get(next).cloned() {
        next += 1;
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let sets = |line: &str| {
            let line = line.trim_start();
            let Some(rest) = line.strip_prefix("Vector2").or_else(|| line.strip_prefix("Vector3")) else { return false };
            let rest = rest.trim_start();
            rest.starts_with(',') || rest.starts_with('=') && !rest.starts_with("==")
        };
        if text.lines().any(sets) {
            return true;
        }
        for after in text.split("require").skip(1) {
            let after = after.trim_start().trim_start_matches('(').trim_start();
            let Some(quote) = after.chars().next().filter(|c| "\"'`".contains(*c)) else { continue };
            let Some(request) = after[1..].split(quote).next() else { continue };
            if let Ok(found) = locate(&path, request)
                && !files.contains(&found)
            {
                files.push(found);
            }
        }
    }
    false
}

/// Rewrites a script. Lines stay where they are, so error messages still point right.
pub fn rewrite(path: &Path, source: Vec<u8>) -> Vec<u8> {
    let marked = has(&source, b"--@gp") || has(&source, b"- @gp");
    // A module with no marks may still hold the helpers of a loop elsewhere, with values they use.
    let helpers = has(&source, b"function") && (has(&source, b"buffer.") || has(&source, b"math.") || has(&source, b"bit32."));
    if !(marked || helpers) || with(|s| s.mode == Mode::Off) {
        return source;
    }
    let Ok(text) = String::from_utf8(source.clone()) else { return source };
    let path = absolute(path);
    if !marked {
        let shares = known_shares(&path, &text);
        return if shares.is_empty() { source } else { spliced(&text, share_edits(&path, shares)) };
    }
    let module = match Module::parse(&path, &text) {
        Ok(module) => Rc::new(module),
        // Luau itself will report the syntax error.
        Err(_) => return source,
    };
    with(|s| s.modules.insert(path.clone(), module.clone()));
    let mut edits = share_edits(&path, module.shares());
    loops(&path, &text, &module, &mut edits);
    spliced(&text, edits)
}

/// What goes in: from, to, the text.
type Edit = (usize, usize, String);

fn spliced(text: &str, mut edits: Vec<Edit>) -> Vec<u8> {
    edits.sort_by_key(|e| e.0);
    let mut out = String::with_capacity(text.len() + edits.len() * 64);
    let mut at = 0;
    for (from, to, with) in edits {
        out.push_str(&text[at..from]);
        out.push_str(&with);
        at = to;
    }
    out.push_str(&text[at..]);
    out.into_bytes()
}

fn share_edits(path: &Path, shares: BTreeMap<usize, Vec<String>>) -> Vec<Edit> {
    let one = |name: String| {
        let id = with(|s| s.source(path, &name));
        format!(" __gpu_share({id}, function() return {name} end)")
    };
    shares.into_iter().map(|(at, names)| (at, at, names.into_iter().map(one).collect())).collect()
}

/// `Module::shares`. Parsing is slow and most modules need none of it, so the answer is kept on
/// disk by what is in the file.
fn known_shares(path: &Path, text: &str) -> BTreeMap<usize, Vec<String>> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    // Counts up when the answers change.
    const MADE: u32 = 2;
    (text, MADE).hash(&mut hasher);
    let file = std::env::temp_dir().join("luaugpu-cache").join(format!("{:016x}.shares", hasher.finish()));
    let read = |made: String| -> Option<BTreeMap<usize, Vec<String>>> {
        let mut lines = made.lines();
        if lines.next_back() != Some("end") {
            return None;
        }
        lines
            .map(|line| {
                let (at, names) = line.split_once(' ')?;
                let at = at.parse().ok().filter(|&at| text.is_char_boundary(at))?;
                Some((at, names.split(' ').map(str::to_string).collect()))
            })
            .collect()
    };
    if let Some(shares) = std::fs::read_to_string(&file).ok().and_then(read) {
        return shares;
    }
    // Luau itself will report a syntax error.
    let Ok(module) = Module::parse(path, text) else { return BTreeMap::new() };
    let shares = module.shares();
    let mut made: String = shares.iter().map(|(at, names)| format!("{at} {}
", names.join(" "))).collect();
    made.push_str("end");
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder).ok();
    }
    std::fs::write(&file, made).ok();
    shares
}

fn has(source: &[u8], what: &[u8]) -> bool {
    source.windows(what.len()).any(|w| w == what)
}

/// The edits that let the marked loops of a module ask for the GPU first.
fn loops(path: &Path, text: &str, module: &Rc<Module>, edits: &mut Vec<Edit>) {
    let (sites, errors) = compile::sites(module);
    for (line, error) in errors {
        say(path, line, "stays Luau", &format!("{error:#}"));
    }
    let mut at = 0;
    for site in sites {
        let from = site.node.for_token().token().start_position().bytes();
        let to = site.node.end_token().token().end_position().bytes();
        if from < at {
            continue; // Inside a loop already taken.
        }
        let loops = compile::nest(&site.node, site.depth).unwrap();
        let mut args = vec![];
        for l in &loops {
            args.push(l.start().to_string().trim().to_string());
            args.push(l.end().to_string().trim().to_string());
        }
        if args.iter().any(|a| a.contains('\n') || a.contains("--")) {
            say(path, site.line, "stays Luau", "its bounds must fit on one line");
            continue;
        }
        let totals: Vec<String> = site.totals.iter().flat_map(|t| t.names.clone()).collect();
        args.extend(totals.iter().cloned());
        args.extend(site.captures.iter().map(|c| c.root.clone()));
        let id = with(|s| {
            s.entries.push(Entry {
                site,
                kernels: HashMap::new(),
                stats: Stats::default(),
                luau_start: None,
                wants: None,
                report: 0,
            });
            s.entries.len() - 1
        });
        let (args, plain) = (args.join(", "), &text[from..to]);
        edits.push((from, to, if totals.is_empty() {
            format!("if not __gpu({id}, {args}) then {plain} __gpu({id}) end")
        } else {
            let news: Vec<String> = (0..totals.len()).map(|i| format!("__gpu_{i}")).collect();
            let news = news.join(", ");
            let names = totals.join(", ");
            format!("do local __gpu_ran, {news} = __gpu({id}, {args}) if __gpu_ran then {names} = {news} else {plain} __gpu({id}) end end")
        }));
        at = to;
    }
}

/// A buffer handed to the GPU for a launch.
pub struct Lent {
    data: *mut u8,
    size: usize,
    writes: bool,
    pub device: u64,
    /// Size class of a block from the pool; 0 for a buffer of the shared heap.
    class: usize,
}

/// Starts CUDA if it has not been.
pub fn start() -> Result<()> {
    with(State::start)
}

/// Puts a buffer on the GPU. `fresh`: its bytes are about to be overwritten, all of them. Comes
/// after `memory::begin`.
pub fn lend(data: *mut u8, size: usize, writes: bool, fresh: bool) -> Result<Lent> {
    with(|s| s.lend(data, size, writes, fresh))
}

/// After the launch: what it wrote is the buffer's.
pub fn settle(lent: Lent) -> Result<()> {
    with(|s| s.settle(lent))
}

enum Value {
    Number(f64),
    Bool(bool),
    Buffer(*mut u8, usize),
    Table(Vec<f64>),
    Vector([f32; 3]),
    Other,
}

/// The array part of a table, when it is all numbers.
unsafe fn numbers(state: *mut lua_State, index: i32) -> Option<Vec<f64>> {
    unsafe {
        let count = ffi::lua_objlen(state, index);
        let mut out = Vec::with_capacity(count);
        for i in 1..=count {
            ffi::lua_rawgeti(state, index, i as _);
            let is_number = ffi::lua_type(state, -1) == ffi::LUA_TNUMBER;
            out.push(ffi::lua_tonumber(state, -1));
            ffi::lua_pop(state, 1);
            if !is_number {
                return None;
            }
        }
        Some(out)
    }
}

/// The value on top of the stack, or in its fields. Takes it off.
unsafe fn value(state: *mut lua_State, fields: &[CString]) -> Value {
    unsafe {
        for (i, field) in fields.iter().enumerate() {
            if ffi::lua_type(state, -1) == ffi::LUA_TVECTOR {
                // `up.X` of a vector from outside; nothing else of one.
                let p = ffi::lua_tovector(state, -1);
                let part = match field.to_bytes() {
                    [c @ (b'x' | b'y' | b'z' | b'X' | b'Y' | b'Z')] if i + 1 == fields.len() => {
                        Some(*p.add(((c | b' ') - b'x') as usize))
                    }
                    _ => None,
                };
                ffi::lua_pop(state, 1);
                return part.map_or(Value::Other, |x| Value::Number(x as f64));
            }
            if ffi::lua_type(state, -1) != ffi::LUA_TTABLE {
                break;
            }
            ffi::lua_rawgetfield(state, -1, field.as_ptr());
            ffi::lua_remove(state, -2);
        }
        let value = match ffi::lua_type(state, -1) {
            ffi::LUA_TNUMBER => Value::Number(ffi::lua_tonumber(state, -1)),
            ffi::LUA_TBOOLEAN => Value::Bool(ffi::lua_toboolean(state, -1) != 0),
            ffi::LUA_TBUFFER => {
                let mut size = 0;
                let data = ffi::lua_tobuffer(state, -1, &mut size);
                Value::Buffer(data.cast(), size)
            }
            ffi::LUA_TTABLE => numbers(state, ffi::lua_gettop(state)).map_or(Value::Other, Value::Table),
            ffi::LUA_TVECTOR => {
                let p = ffi::lua_tovector(state, -1);
                Value::Vector([*p, *p.add(1), *p.add(2)])
            }
            _ => Value::Other,
        };
        ffi::lua_pop(state, 1);
        value
    }
}

/// The bounds and totals, the captures and the shared values of a call.
unsafe fn values(state: *mut lua_State, wants: &Wants, functions: &[c_int]) -> Vec<Value> {
    unsafe {
        let top = ffi::lua_gettop(state);
        ffi::lua_checkstack(state, 8);
        let bounds = top as usize - 1 - wants.captures.len();
        let mut out = Vec::with_capacity(top as usize + functions.len());
        for i in 0..top - 1 {
            ffi::lua_pushvalue(state, i + 2);
            let fields = (i as usize).checked_sub(bounds).map_or(&[][..], |c| &wants.captures[c]);
            out.push(value(state, fields));
        }
        for ((_, fields), function) in wants.shared.iter().zip(functions) {
            ffi::lua_rawgeti(state, ffi::LUA_REGISTRYINDEX, *function as _);
            // It only gives back a local.
            ffi::lua_call(state, 0, 1);
            out.push(value(state, fields));
        }
        out
    }
}

/// What the loop needs, and the functions that give its shared values.
fn wants(s: &mut State, id: usize) -> Result<(Rc<Wants>, Vec<c_int>)> {
    let found = match &s.entries[id].wants {
        Some(found) => found.clone(),
        None => {
            let fields = |value: &Outside| -> Vec<CString> {
                value.fields.iter().map(|f| CString::new(f.as_str()).unwrap()).collect()
            };
            let modules = RefCell::new(&mut s.modules);
            let resolver = |from: &Path, request: &str| resolve(&mut modules.borrow_mut(), from, request);
            let values = compile::shared(&s.entries[id].site, &resolver)?;
            let shared = values.iter().map(|v| (s.source(&v.module, &v.value.root), fields(&v.value))).collect();
            let captures = s.entries[id].site.captures.iter().map(fields).collect();
            let made = Rc::new(Wants { captures, shared, values });
            s.entries[id].wants = Some(made.clone());
            made
        }
    };
    let functions = found
        .shared
        .iter()
        .map(|(source, _)| {
            let source = &s.sources[*source];
            source.function.with_context(|| format!("`{}` of {} is not known yet", source.name, source.module.display()))
        })
        .collect::<Result<_>>()?;
    Ok((found, functions))
}

/// `__gpu_share(id, function)`: the function gives a top-level value of the module running.
pub unsafe extern "C-unwind" fn share_call(state: *mut lua_State) -> c_int {
    unsafe {
        let id = ffi::lua_tonumber(state, 1) as usize;
        let function = ffi::lua_ref(state, 2);
        if let Some(old) = with(|s| s.sources[id].function.replace(function)) {
            ffi::lua_unref(state, old);
        }
    }
    0
}

/// `__gpu(id, from, to, ..., totals..., captures...)`: true when the loop ran on the GPU, then the
/// new totals.
/// `__gpu(id)`: the Luau fallback has ended.
pub unsafe extern "C-unwind" fn gpu_call(state: *mut lua_State) -> c_int {
    unsafe {
        let ran = match run(state) {
            Ok(Some((totals, first))) => {
                ffi::lua_checkstack(state, totals.len() as c_int + 1);
                ffi::lua_pushboolean(state, 1);
                for (i, total) in totals.iter().enumerate() {
                    match total {
                        Some(value) => ffi::lua_pushnumber(state, *value),
                        None => ffi::lua_pushvalue(state, first + i as c_int),
                    }
                }
                return 1 + totals.len() as c_int;
            }
            Ok(None) => Ok(false),
            Err(error) => Err(Plain::new(error)),
        };
        answer(state, ran)
    }
}

/// `gpu.wait()`: until the GPU has done everything. Raises what went wrong in async loops.
pub unsafe extern "C-unwind" fn wait_call(state: *mut lua_State) -> c_int {
    unsafe {
        let result = with(|s| {
            if s.error_flag == 0 {
                return Ok(true);
            }
            cuda().wait()?;
            finished(s)?;
            Ok(true)
        });
        answer(state, result.map_err(Plain::new))
    }
}

/// An error message without anything to drop: lua_error does not return.
#[derive(Clone, Copy)]
struct Plain([u8; 400], usize);

impl Plain {
    fn new(error: anyhow::Error) -> Self {
        use std::io::Write;
        let mut text = [0u8; 400];
        let mut rest = &mut text[..];
        write!(rest, "{error:#}").ok();
        let left = rest.len();
        Plain(text, 400 - left)
    }
}

unsafe fn answer(state: *mut lua_State, result: std::result::Result<bool, Plain>) -> c_int {
    unsafe {
        match result {
            Ok(ran) => {
                ffi::lua_pushboolean(state, ran as i32);
                1
            }
            Err(Plain(text, length)) => {
                ffi::lua_pushlstring(state, text.as_ptr().cast(), length);
                ffi::lua_error(state)
            }
        }
    }
}

/// The new totals (None: as before) and where on the stack the old ones start. None: not run.
unsafe fn run(state: *mut lua_State) -> Result<Option<(Vec<Option<f64>>, c_int)>> {
    let id = unsafe { ffi::lua_tonumber(state, 1) } as usize;
    if unsafe { ffi::lua_gettop(state) } == 1 {
        with(|s| {
            let stats = &mut s.entries[id];
            if let Some((start, work)) = stats.luau_start.take() {
                let took = start.elapsed();
                stats.stats.luau += took;
                stats.stats.luau_rate = Some(took.as_secs_f64() / work);
            }
        });
        return Ok(Some((vec![], 0)));
    }
    let known = with(|s| wants(s, id));
    let ran = known.and_then(|(wants, functions)| {
        let values = unsafe { values(state, &wants, &functions) };
        with(|s| attempt(s, id, &wants, &values))
    });
    let first = 2 + 2 * with(|s| s.entries[id].site.depth) as c_int;
    ran.map(|totals| totals.map(|totals| (totals, first))).or_else(|error| {
        if error.is::<OutOfBounds>() || error.is::<Race>() {
            return Err(error);
        }
        with(|s| give_up(s, id, format!("{error:#}")));
        Ok(None)
    })
}

#[derive(Debug)]
struct OutOfBounds {
    line: i64,
    /// The file, when it is another loop that is to blame.
    file: Option<String>,
}

impl std::fmt::Display for OutOfBounds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "buffer access out of bounds (in a --@gpu loop, ")?;
        if let Some(file) = &self.file {
            write!(f, "{file}, ")?;
        }
        write!(f, "line {})", self.line)
    }
}
impl std::error::Error for OutOfBounds {}

/// Two iterations that depend on each other.
#[derive(Debug)]
struct Race(String);
impl std::fmt::Display for Race {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Race {}

/// Reads the reports of the async loops, once the GPU is done.
fn finished(s: &mut State) -> Result<()> {
    let mut first = Ok(());
    for id in std::mem::take(&mut s.running) {
        let entry = &s.entries[id];
        let report = take_report(entry.report)?;
        if report[0] != 0 && first.is_ok() {
            let file = Some(entry.site.module.path.display().to_string());
            first = Err(OutOfBounds { line: report[0], file }.into());
        }
    }
    first
}

fn take_report(at: u64) -> Result<[i64; REPORT / 8]> {
    let mut report = [0i64; REPORT / 8];
    unsafe { cuda().download(report.as_mut_ptr().cast(), at, REPORT)? };
    if report[..2] != [0, 0] {
        cuda().zero(at, REPORT)?;
    }
    Ok(report)
}

/// The note of an access: the loop variables and the line.
fn who(site: &Site, ranges: &[(i64, i64)], entry: i64) -> (String, i64) {
    let mut rest = ((entry & i64::MAX) >> 20) - 1;
    let loops = compile::nest(&site.node, site.depth).unwrap();
    let mut parts = vec![];
    for (l, (from, size)) in loops.iter().zip(ranges).rev() {
        parts.push(format!("{} = {}", l.index_variable().token(), from + rest % size));
        rest /= size;
    }
    parts.reverse();
    (parts.join(", "), entry & 0xFFFFF)
}

fn race(site: &Site, ranges: &[(i64, i64)], report: &[i64], name: &str) -> Race {
    let (a, line) = who(site, ranges, report[3]);
    let (b, other) = who(site, ranges, report[4]);
    let byte = report[2];
    Race(if report[1] == 1 {
        format!("--@gpu race: {a} (line {line}) and {b} (line {other}) both write byte {byte} of `{name}`")
    } else if a == b {
        format!("--@gpu race: {a} (line {line}) writes byte {byte} of `{name}`, which other iterations read (line {other})")
    } else {
        format!("--@gpu race: {a} (line {line}) writes byte {byte} of `{name}`, which {b} (line {other}) reads")
    })
}

/// Tells why a loop is not on the GPU, with a hint at what to change when there is one.
fn say(path: &Path, line: usize, what: &str, why: &str) {
    let shown = std::env::current_dir().ok().and_then(|here| path.strip_prefix(here).ok().map(Path::to_path_buf));
    eprintln!("[gpu] {}:{line} {what}: {why}", shown.as_deref().unwrap_or(path).display());
    if let Some(hint) = hint(why) {
        eprintln!("      {hint}");
    }
}

/// What to do about the common reasons a loop cannot go to the GPU.
fn hint(why: &str) -> Option<&'static str> {
    let has = |text: &str| why.contains(text);
    Some(if has("not supported in a --@gpu loop: `\"") || has("not supported in a --@gpu loop: `'") || has("..") {
        "Strings cannot go to the GPU. Work with numbers in the loop, and make the text after it."
    } else if has("not supported in a --@gpu loop: `{") {
        "Tables cannot be made in the loop. Use locals, or write the values to a buffer."
    } else if has("table `CFrame`") {
        "CFrames are not supported in --@gpu loops. Use Vector3s, or x, y and z numbers."
    } else if has("through a local") {
        "A function's result can be used as it is, but its fields only through a local."
    } else if has("unknown table") {
        "In the loop you can call math, bit32, buffer and your own functions, nothing else."
    } else if has("function print") || has("function warn") {
        "Printing happens on the CPU. Keep the results in a buffer and print them after the loop."
    } else if has("is not a number, boolean, vector, buffer or array of numbers") {
        "From outside the loop, only numbers, booleans, vectors, buffers and arrays of numbers can be used."
    } else if has("and also read it") {
        "Add to it with `x += value` (or use math.min / math.max), without reading it otherwise."
    } else if has("cannot write tables") || has("only buffers can be written") {
        "Results go into a buffer: buffer.writef64(out, i * 8, value)."
    } else if has("cannot return") || has("cannot break") {
        "All iterations run at once, so one cannot stop the others. Write a flag to a buffer instead."
    } else {
        return None;
    })
}

fn give_up(s: &mut State, id: usize, why: String) {
    let entry = &mut s.entries[id];
    if entry.stats.reason.as_ref() != Some(&why) {
        say(&entry.site.module.path, entry.site.line, "runs as Luau", &why);
        entry.stats.reason = Some(why);
    }
}

fn outside_names(site: &Site, wants: &Wants) -> Vec<String> {
    site.captures.iter().map(Outside::name).chain(wants.values.iter().map(|v| v.value.name())).collect()
}

/// Puts together what the iterations left for each total, in their order, so the result is the one
/// Luau gets. (Sums of a fast loop are made of sums.) None: the variable stays as it was. And whether
/// the CPU had to go through every iteration.
fn fold(s: &mut State, totals: &[Total], slots: &[(usize, usize)], fast: bool, at: u64, count: usize, before: &[Value]) -> Result<(Vec<Option<f64>>, bool)> {
    const CHUNK: usize = 1024;
    let list = |from: u64, size: usize| -> Result<Vec<f64>> {
        let mut out = vec![0f64; size];
        unsafe { cuda().download(out.as_mut_ptr().cast(), from, size * 8)? };
        Ok(out)
    };
    let many = count >= 32 * CHUNK;
    // Per chunk: the sum, or the best and its place.
    let reduced = |s: &mut State, from: u64, op: i64| -> Result<Vec<f64>> {
        let chunk = CHUNK.max(count / 16384);
        let chunks = count.div_ceil(chunk);
        let size = if op == 0 { chunks } else { chunks * 2 };
        let (to, class) = s.take(size * 8)?;
        let args =
            [Arg::I64(chunks as i64), Arg::I64(chunk as i64), Arg::I64(count as i64), Arg::I64(op), Arg::Ptr(from), Arg::Ptr(to)];
        let out = cuda().launch(s.reduce, chunks as i64, &args).and_then(|()| cuda().wait()).and_then(|()| list(to, size));
        s.pool.entry(class).or_default().push(to);
        out
    };
    let (mut out, mut ordered) = (vec![], false);
    for (number, total) in totals.iter().enumerate() {
        let Value::Number(mut value) = before[out.len()] else { unreachable!() };
        let mine: Vec<u64> =
            slots.iter().enumerate().filter(|(_, s)| s.0 == number).map(|(i, _)| at + (i * count * 8) as u64).collect();
        match total.kind {
            TotalKind::Add => {
                if fast && many {
                    for from in mine {
                        value = reduced(s, from, 0)?.into_iter().fold(value, |a, b| a + b);
                    }
                } else if let Some(sum) = whole_sum(value, many, &mine, |from| reduced(s, from, 5))? {
                    value = sum;
                } else {
                    ordered = true;
                    let lists = mine.into_iter().map(|from| list(from, count)).collect::<Result<Vec<_>>>()?;
                    match lists.as_slice() {
                        [one] => value = one.iter().fold(value, |a, b| a + b),
                        _ => {
                            for i in 0..count {
                                value = lists.iter().fold(value, |a, l| a + l[i]);
                            }
                        }
                    }
                }
                out.push(Some(value));
            }
            TotalKind::Best { greater, equal } => {
                let op = 1 + greater as i64 + 2 * equal as i64;
                let better = |e: f64, best: f64| match op {
                    1 => e < best,
                    2 => e > best,
                    3 => e <= best,
                    _ => e >= best,
                };
                let mut place = None;
                if many {
                    for pair in reduced(s, mine[0], op)?.chunks(2) {
                        if better(pair[0], value) {
                            value = pair[0];
                            place = Some(pair[1] as usize);
                        }
                    }
                } else {
                    for (i, e) in list(mine[0], count)?.into_iter().enumerate() {
                        if better(e, value) {
                            value = e;
                            place = Some(i);
                        }
                    }
                }
                for (part, from) in mine.into_iter().enumerate() {
                    out.push(match place {
                        None => None,
                        Some(_) if part == 0 => Some(value),
                        Some(i) => Some(list(from + (i * 8) as u64, 1)?[0]),
                    });
                }
            }
        }
    }
    Ok((out, ordered))
}

/// The sum when order does not matter: all whole numbers, and too small together to be rounded.
fn whole_sum(
    before: f64,
    many: bool,
    lists: &[u64],
    mut reduced: impl FnMut(u64) -> Result<Vec<f64>>,
) -> Result<Option<f64>> {
    if !many || before.floor() != before {
        return Ok(None);
    }
    let (mut sum, mut size) = (before, before.abs());
    for from in lists {
        for pair in reduced(*from)?.chunks(2) {
            sum += pair[0];
            size += pair[1];
        }
        // Not a number is not less.
        if !(size < 9007199254740992.0) {
            return Ok(None);
        }
    }
    Ok(Some(sum))
}

fn attempt(s: &mut State, id: usize, wants: &Wants, values: &[Value]) -> Result<Option<Vec<Option<f64>>>> {
    let depth = s.entries[id].site.depth;
    let (bounds, outside) = values.split_at(depth * 2);
    let assigned: usize = s.entries[id].site.totals.iter().map(|t| t.names.len()).sum();
    let (totals, outside) = outside.split_at(assigned);
    let mut count = 1.0;
    let mut ranges = vec![];
    for pair in bounds.chunks(2) {
        let [Value::Number(from), Value::Number(to)] = pair else { bail!("loop bounds must be numbers") };
        let size = (to - from).floor() + 1.0;
        if size <= 0.0 {
            return Ok(Some(vec![None; assigned]));
        }
        if from.fract() != 0.0 || from.abs() > 2e9 || to.abs() > 2e9 {
            bail!("loop bounds must be whole numbers below 2^31");
        }
        count *= size;
        ranges.push((*from as i64, size as i64));
    }
    let load = load(outside, count);
    if !worth(s, id, count, &load) {
        let entry = &mut s.entries[id];
        entry.stats.luau_calls += 1;
        entry.luau_start = Some((Instant::now(), load.work));
        return Ok(None);
    }
    s.start()?;
    let kinds: Vec<Ty> = outside
        .iter()
        .enumerate()
        .map(|(i, value)| {
            Ok(match value {
                Value::Number(v) if v.fract() == 0.0 && v.abs() < 9007199254740992.0 && !(*v == 0.0 && v.is_sign_negative()) => {
                    Ty::Int(width(*v))
                }
                Value::Number(_) => Ty::Num,
                Value::Bool(_) => Ty::Bool,
                Value::Buffer(..) => Ty::Buf,
                Value::Table(_) => Ty::Table,
                Value::Vector(_) => Ty::Vec,
                Value::Other => bail!("`{}` is not a number, boolean, vector, buffer or array of numbers", outside_names(&s.entries[id].site, wants)[i]),
            })
        })
        .collect::<Result<_>>()?;
    let names = if s.mode == Mode::Check { outside_names(&s.entries[id].site, wants) } else { vec![] };
    let widths: Vec<u8> = ranges.iter().map(|(from, size)| width((*from).abs().max((from + size - 1).abs()) as f64)).collect();
    let Some(built) = build(s, id, &wants.values, (widths, kinds.clone()))? else { return Ok(None) };

    let start = Instant::now();
    // One device copy per buffer, even when it is captured under two names.
    let mut wanted: Vec<(*mut u8, usize, bool)> = vec![];
    for (value, writes) in outside.iter().zip(&built.writes) {
        let (data, size) = match value {
            Value::Buffer(data, size) => (*data, *size),
            Value::Table(list) => (list.as_ptr() as *mut u8, list.len() * 8),
            _ => continue,
        };
        match wanted.iter_mut().find(|w| w.0 == data) {
            Some(found) => found.2 |= writes,
            None => wanted.push((data, size, *writes)),
        }
    }
    let left = count as usize * built.slots.len() * 8;
    if left > 1 << 30 {
        bail!("too many iterations for the variables it assigns");
    }
    // After the kernel it would be too late to leave the loop to Luau.
    let mut first = 0;
    for total in &s.entries[id].site.totals {
        if !matches!(totals[first], Value::Number(_)) {
            bail!("`{}` is not a number", total.names[0]);
        }
        first += total.names.len();
    }
    if left > 0 && s.reduce == 0 {
        s.reduce = cuda().kernel(compile::REDUCE, false)?;
    }
    memory::begin();
    let copies = wanted.into_iter().map(|(data, size, writes)| s.lend(data, size, writes, false)).collect::<Result<Vec<_>>>()?;
    let cuda = cuda();
    let check = s.mode == Mode::Check;
    let shadows = if check { shadows(s, &copies)? } else { vec![] };
    // What the host must see at once cannot be waited for later.
    let later = s.entries[id].site.later
        && !check
        && s.entries[id].stats.gpu_calls >= TIMED
        && copies.iter().all(|c| c.class == 0 || !c.writes);
    let report = if later { own_report(s, id)? } else { s.error_flag };
    let mut args = vec![Arg::I64(count as i64), Arg::Ptr(report)];
    let room = if left > 0 { Some(s.take(left)?) } else { None };
    args.extend(room.map(|r| Arg::Ptr(r.0)));
    for (from, size) in &ranges {
        args.push(Arg::I64(*from));
        args.push(Arg::I64(*size));
    }
    for (value, kind) in outside.iter().zip(&kinds) {
        match *value {
            Value::Number(v) => args.push(if *kind == Ty::Num { Arg::F64(v) } else { Arg::I64(v as i64) }),
            Value::Bool(b) => args.push(Arg::I64(b as i64)),
            // A float fits a double exactly; the kernel makes it a float again.
            Value::Vector(v) => args.extend(v.map(|x| Arg::F64(x as f64))),
            Value::Table(ref list) => {
                let data = list.as_ptr() as *mut u8;
                args.push(Arg::Ptr(copies.iter().find(|c| c.data == data).unwrap().device));
                args.push(Arg::I64(list.len() as i64));
            }
            Value::Buffer(data, size) => {
                let device = copies.iter().find(|c| c.data == data).unwrap().device;
                args.push(Arg::Ptr(device));
                args.push(Arg::I64(size as i64));
                if check {
                    let (w, r) = shadows.iter().find(|s| s.data == data).map_or((0, 0), |s| (s.w, s.r));
                    args.push(Arg::Ptr(w));
                    args.push(Arg::Ptr(r));
                }
            }
            Value::Other => unreachable!(),
        }
    }
    let before = Instant::now();
    cuda.launch(built.function, count as i64, &args)?;
    if later {
        s.running.push(id);
        for copy in copies {
            s.settle(copy)?;
        }
        let stats = &mut s.entries[id].stats;
        stats.gpu_calls += 1;
        stats.gpu += start.elapsed();
        return Ok(Some(vec![]));
    }
    cuda.wait()?;
    let alone = before.elapsed();
    let mut folded = Ok((vec![], false));
    if let Some((at, class)) = room {
        let site = &s.entries[id].site;
        let (list, fast) = (site.totals.clone(), site.fast);
        folded = fold(s, &list, &built.slots, fast, at, count as usize, totals);
        s.pool.entry(class).or_default().push(at);
    }
    let kernel = before.elapsed();
    let late = finished(s);
    for shadow in &shadows {
        let args = [Arg::I64(shadow.size as i64), Arg::Ptr(report), Arg::Ptr(shadow.w), Arg::Ptr(shadow.r)];
        cuda.launch(s.check_reads, shadow.size as i64, &args)?;
        cuda.wait()?;
    }
    let report = take_report(report)?;
    for copy in copies {
        s.settle(copy)?;
    }
    for shadow in &shadows {
        cuda.free(shadow.w)?;
        cuda.free(shadow.r)?;
    }
    late?;
    if report[0] != 0 {
        return Err(OutOfBounds { line: report[0], file: None }.into());
    }
    if report[1] != 0 {
        let data = shadows.iter().find(|s| s.w == report[5] as u64).unwrap().data;
        let at = outside.iter().position(|v| matches!(v, Value::Buffer(d, _) if *d == data)).unwrap();
        let race = race(&s.entries[id].site, &ranges, &report, &names[at]);
        eprintln!("[gpu] {}: {race}", s.entries[id].site.module.path.display());
        return Err(race.into());
    }
    let stats = &mut s.entries[id].stats;
    stats.gpu_calls += 1;
    stats.gpu += start.elapsed();
    stats.kernel += kernel;
    let (folded, ordered) = folded?;
    stats.doubtful = ordered && kernel > alone * 4;
    stats.kernel_rate = Some(kernel.as_secs_f64() / load.work);
    Ok(Some(folded))
}

/// Who wrote and who read each byte of a buffer the kernel writes: 8 bytes each.
struct Shadow {
    data: *mut u8,
    size: usize,
    w: u64,
    r: u64,
}

fn shadows(s: &mut State, copies: &[Lent]) -> Result<Vec<Shadow>> {
    if s.check_reads == 0 {
        s.check_reads = cuda().kernel(compile::CHECK_READS, false)?;
    }
    let mut made: Vec<Shadow> = vec![];
    let make = |size: usize| -> Result<u64> {
        let at = cuda().alloc(size)?;
        cuda().zero(at, size)?;
        Ok(at)
    };
    for copy in copies.iter().filter(|c| c.writes && c.size > 0) {
        let pair = make(copy.size * 8).and_then(|w| match make(copy.size * 8) {
            Ok(r) => Ok((w, r)),
            Err(error) => {
                cuda().free(w)?;
                Err(error)
            }
        });
        match pair {
            Ok((w, r)) => made.push(Shadow { data: copy.data, size: copy.size, w, r }),
            Err(_) => {
                for shadow in &made {
                    cuda().free(shadow.w)?;
                    cuda().free(shadow.r)?;
                }
                bail!("not checked: the GPU lacks the memory ({} MB for one buffer)", copy.size / (1 << 16));
            }
        }
    }
    Ok(made)
}

/// The report of an async loop, which waits for its own errors.
fn own_report(s: &mut State, id: usize) -> Result<u64> {
    if s.entries[id].report == 0 {
        let at = cuda().alloc(REPORT)?;
        cuda().zero(at, REPORT)?;
        s.entries[id].report = at;
    }
    Ok(s.entries[id].report)
}

/// Bits a whole number needs, rounded up so that near values share a kernel.
fn width(value: f64) -> u8 {
    let bits = compile::bits_of(value);
    [8, 12, 16, 24, 32, 53].into_iter().find(|b| bits <= *b).unwrap_or(64)
}

struct Load {
    /// How much there is to do. Bytes count too: one iteration may walk a whole row.
    work: f64,
    /// Bytes the GPU lacks.
    upload: f64,
    /// Bytes Luau lacks.
    bring_back: f64,
}

fn load(captures: &[Value], count: f64) -> Load {
    let mut load = Load { work: count, upload: 0.0, bring_back: 0.0 };
    for value in captures {
        match value {
            Value::Buffer(data, size) => {
                load.work += *size as f64;
                match memory::owner(*data) {
                    memory::Owner::Host => load.upload += *size as f64,
                    memory::Owner::Both => {}
                    memory::Owner::Gpu => load.bring_back += *size as f64,
                }
            }
            Value::Table(list) => load.upload += list.len() as f64 * 8.0,
            _ => {}
        }
    }
    load
}

/// Is the GPU likely to be faster, transfers included?
fn worth(s: &State, id: usize, count: f64, load: &Load) -> bool {
    /// Bytes per second either way, and the cost of a launch.
    const TRANSFER: f64 = 6e9;
    const LAUNCH: f64 = 1e-4;
    match s.mode {
        Mode::Off => return false,
        Mode::Force | Mode::Check => return true,
        Mode::Auto => {}
    }
    let stats = &s.entries[id].stats;
    let Some(luau) = stats.luau_rate else { return count >= FIRST_GPU_COUNT && !stats.doubtful };
    let gpu = LAUNCH + load.upload / TRANSFER + stats.kernel_rate.unwrap_or(0.0) * load.work;
    gpu < luau * load.work + load.bring_back / TRANSFER
}

fn build(s: &mut State, id: usize, shared: &[Shared], key: Key) -> Result<Option<Rc<Built>>> {
    if let Some(found) = s.entries[id].kernels.get(&key) {
        return Ok(found.clone());
    }
    let start = Instant::now();
    let modules = RefCell::new(&mut s.modules);
    let resolver = |from: &Path, request: &str| resolve(&mut modules.borrow_mut(), from, request);
    let made = compile::kernel(&s.entries[id].site, shared, &key.0, &key.1, s.mode == Mode::Check, &resolver);
    let made = match made {
        Ok(made) => made,
        Err(error) => {
            s.entries[id].kernels.insert(key, None);
            give_up(s, id, format!("{error:#}"));
            return Ok(None);
        }
    };
    if std::env::var_os("LUAUGPU_DUMP").is_some() {
        eprintln!("{}", made.source);
    }
    let fast = s.entries[id].site.fast;
    let function = cuda().kernel(&made.source, fast);
    let built = match function {
        Ok(function) => Some(Rc::new(Built { function, writes: made.writes, slots: made.slots })),
        Err(error) => {
            give_up(s, id, format!("{error:#}"));
            None
        }
    };
    let entry = &mut s.entries[id];
    entry.stats.compile += start.elapsed();
    entry.kernels.insert(key, built.clone());
    Ok(built)
}

fn resolve(modules: &mut HashMap<PathBuf, Rc<Module>>, from: &Path, request: &str) -> Result<Rc<Module>> {
    let path = locate(from, request)?;
    if let Some(found) = modules.get(&path) {
        return Ok(found.clone());
    }
    let source = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let parsed = Rc::new(Module::parse(&path, &source)?);
    modules.insert(path, parsed.clone());
    Ok(parsed)
}

/// What every loop did, on stderr, when LUAUGPU_STATS is set.
pub fn report() {
    with(|s| {
        if !s.running.is_empty()
            && let Err(error) = cuda().wait().and_then(|()| finished(s))
        {
            eprintln!("[gpu] {error:#}");
        }
        if !s.verbose {
            return;
        }
        let moved = memory::counters();
        eprintln!(
            "[gpu] big buffers: {:.1} MB uploaded, {:.1} MB brought back",
            moved.uploaded as f64 / 1e6,
            moved.downloaded as f64 / 1e6
        );
        for entry in &s.entries {
            let x = &entry.stats;
            let name = entry.site.module.path.file_name().unwrap_or_default().to_string_lossy();
            eprintln!(
                "[gpu] {name}:{} gpu {}x {:.1} ms (kernel {:.1}, build {:.0}), luau {}x {:.1} ms{}",
                entry.site.line,
                x.gpu_calls,
                x.gpu.as_secs_f64() * 1e3,
                x.kernel.as_secs_f64() * 1e3,
                x.compile.as_secs_f64() * 1e3,
                x.luau_calls,
                x.luau.as_secs_f64() * 1e3,
                x.reason.as_ref().map(|r| format!(" ({r})")).unwrap_or_default(),
            );
        }
    });
}
