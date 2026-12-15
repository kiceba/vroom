//! Luau to CUDA C++: finds `for` loops marked `--@gpu`, and turns each into a kernel.
//!
//! Numbers are doubles like Luau's, except where a value is known to be a whole number (loop
//! counters, whole captured values, integer buffer reads and sums, differences and products of
//! those), which stays an `i64` because double arithmetic is slow on consumer GPUs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result, anyhow, bail};
use full_moon::ast::{
    Ast, BinOp, Block, Call, CompoundOp, Expression, FunctionArgs, FunctionBody, FunctionCall, Index, LastStmt,
    NumericFor, Parameter, Prefix, Stmt, Suffix, UnOp, Var, VarExpression,
};
use full_moon::node::Node;
use full_moon::tokenizer::{TokenReference, TokenType};
use full_moon::visitors::Visitor;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ty {
    /// A whole number below 2^bits in size. Past 53 bits Luau would round, so it becomes Num.
    Int(u8),
    Num,
    /// A double in `fast` mode: what whole numbers past 53 bits become.
    Wide,
    Bool,
    Buf,
    /// An array of numbers, read only.
    Table,
    /// A Vector3, Vector2 or vector: three 32-bit floats, as in Roblox and Luau.
    Vec,
}

impl Ty {
    fn c(self) -> &'static str {
        match self {
            Ty::Int(_) => "i64",
            Ty::Num => "real",
            Ty::Wide => "double",
            Ty::Bool => "bool",
            Ty::Buf => "Buf",
            Ty::Table => "Table",
            Ty::Vec => "V3",
        }
    }
    fn numeric(self) -> bool {
        matches!(self, Ty::Int(_) | Ty::Num | Ty::Wide)
    }
    fn bits(self) -> Option<u8> {
        match self {
            Ty::Int(bits) => Some(bits),
            _ => None,
        }
    }
    fn join(self, other: Ty) -> Result<Ty> {
        match (self, other) {
            (a, b) if a == b => Ok(a),
            (Ty::Int(a), Ty::Int(b)) => Ok(Ty::Int(a.max(b))),
            (Ty::Wide, b) | (b, Ty::Wide) if b.numeric() => Ok(Ty::Wide),
            (a, b) if a.numeric() && b.numeric() => Ok(Ty::Num),
            (a, b) => bail!("a value is {a:?} in one place and {b:?} in another"),
        }
    }
}

/// A parsed file and what its top level binds.
pub struct Module {
    pub path: PathBuf,
    pub ast: Ast,
    functions: HashMap<String, FunctionBody>,
    constants: HashMap<String, f64>,
    requires: HashMap<String, String>,
    /// Other top-level locals, and where the statement that declares each ends.
    values: HashMap<String, usize>,
}

/// A value from outside a kernel: a name, and the fields to follow from it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Outside {
    pub root: String,
    pub fields: Vec<String>,
}

impl Outside {
    /// The way it is written in Luau.
    pub fn name(&self) -> String {
        std::iter::once(&self.root).chain(&self.fields).cloned().collect::<Vec<_>>().join(".")
    }
    fn c(&self) -> String {
        format!("c_{}", self.name().replace('.', "__"))
    }
}

/// A value at the top level of a module that a helper of the kernel uses.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Shared {
    pub module: PathBuf,
    pub value: Outside,
}

/// One `--@gpu` loop.
pub struct Site {
    pub module: Rc<Module>,
    pub node: NumericFor,
    /// How many perfectly nested loops run as one.
    pub depth: usize,
    /// float32 and fused multiply-add: faster, not bit-equal to Luau.
    pub fast: bool,
    /// Luau goes on while the GPU works.
    pub later: bool,
    pub line: usize,
    /// Outside variables the loop assigns.
    pub totals: Vec<Total>,
    /// Outside values the loop uses, in argument order.
    pub captures: Vec<Outside>,
    /// The helpers it calls.
    calls: Vec<Called>,
}

/// Outside variables that a loop assigns in a way that can be put together afterwards.
#[derive(Clone, PartialEq, Debug)]
pub struct Total {
    /// The variable, then (Best) those that go along with it.
    pub names: Vec<String>,
    pub kind: TotalKind,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TotalKind {
    /// `x += e`, `x -= e`
    Add,
    /// `x = math.min(x, e)`, `if e < x then x = e; y = ... end`: the first of the smallest, the last
    /// of them with `<=`; `greater`: the largest.
    Best { greater: bool, equal: bool },
}

/// A statement that a total is made of.
struct Step<'a> {
    total: Total,
    /// What must hold.
    conditions: Vec<&'a Expression>,
    /// What each of the names is given.
    values: Vec<&'a Expression>,
    /// It is taken away.
    negative: bool,
}

fn bare(expression: &Expression) -> &Expression {
    match expression {
        Expression::Parentheses { expression, .. } => bare(expression),
        other => other,
    }
}

fn is_name(expression: &Expression, name: &str) -> bool {
    matches!(bare(expression), Expression::Var(Var::Name(n)) if text(n) == name)
}

/// Reads a statement as a step of a total, if it looks like one.
fn step(stmt: &Stmt) -> Option<Step<'_>> {
    let one = |name: String, kind, value, negative| {
        let total = Total { names: vec![name], kind };
        Some(Step { total, conditions: vec![], values: vec![value], negative })
    };
    match stmt {
        Stmt::CompoundAssignment(a) => {
            let Var::Name(name) = a.lhs() else { return None };
            let negative = match a.compound_operator() {
                CompoundOp::PlusEqual(_) => false,
                CompoundOp::MinusEqual(_) => true,
                _ => return None,
            };
            one(text(name), TotalKind::Add, a.rhs(), negative)
        }
        Stmt::Assignment(a) => {
            if a.variables().len() != 1 || a.expressions().len() != 1 {
                return None;
            }
            let Var::Name(name) = a.variables().iter().next()? else { return None };
            let name = text(name);
            match bare(a.expressions().iter().next()?) {
                Expression::BinaryOperator { lhs, binop, rhs } if is_name(lhs, &name) => match binop {
                    BinOp::Plus(_) => one(name, TotalKind::Add, &**rhs, false),
                    BinOp::Minus(_) => one(name, TotalKind::Add, &**rhs, true),
                    _ => None,
                },
                Expression::FunctionCall(call) => {
                    let (table, function, args) = plain_call(call)?;
                    let [first, value] = args.as_slice() else { return None };
                    let greater = match function.as_str() {
                        "min" => false,
                        "max" => true,
                        _ => return None,
                    };
                    if table.as_deref() != Some("math") || !is_name(first, &name) {
                        return None;
                    }
                    one(name, TotalKind::Best { greater, equal: false }, value, false)
                }
                _ => None,
            }
        }
        Stmt::If(i) => {
            if i.binding().is_some() || i.else_if().is_some() || i.else_block().is_some() || i.block().last_stmt().is_some() {
                return None;
            }
            let mut given: Vec<(String, &Expression)> = vec![];
            for stmt in i.block().stmts() {
                let Stmt::Assignment(a) = stmt else { return None };
                if a.variables().len() != a.expressions().len() {
                    return None;
                }
                for (var, value) in a.variables().iter().zip(a.expressions()) {
                    let Var::Name(name) = var else { return None };
                    let name = text(name);
                    if given.iter().any(|g| g.0 == name) {
                        return None;
                    }
                    given.push((name, value));
                }
            }
            let mut condition = bare(i.condition());
            let mut conditions = vec![];
            if let Expression::BinaryOperator { lhs, binop: BinOp::And(_), rhs } = condition {
                conditions.push(&**lhs);
                condition = bare(rhs);
            }
            let Expression::BinaryOperator { lhs, binop, rhs } = condition else { return None };
            // As `lhs < rhs` or the like.
            let (greater, equal) = match binop {
                BinOp::LessThan(_) => (false, false),
                BinOp::LessThanEqual(_) => (false, true),
                BinOp::GreaterThan(_) => (true, false),
                BinOp::GreaterThanEqual(_) => (true, true),
                _ => return None,
            };
            let written = |e: &Expression| bare(e).to_string().trim().to_string();
            let find = |best: &Expression, value: &Expression| {
                given.iter().position(|(name, v)| is_name(best, name) && written(v) == written(value))
            };
            let (at, greater) = match (find(rhs, lhs), find(lhs, rhs)) {
                (Some(at), _) => (at, greater),
                (None, Some(at)) => (at, !greater),
                _ => return None,
            };
            given.swap(0, at);
            let (names, values) = given.into_iter().unzip();
            Some(Step { total: Total { names, kind: TotalKind::Best { greater, equal } }, conditions, values, negative: false })
        }
        _ => None,
    }
}

/// `table.name` or `name`, as a call has it.
type Called = (Option<String>, String);

pub struct Kernel {
    pub source: String,
    /// Per capture, then per shared value: whether the kernel writes the buffer.
    pub writes: Vec<bool>,
    /// What the kernel leaves per iteration: which total, and which of its names.
    pub slots: Vec<(usize, usize)>,
}

pub type Resolver<'a> = dyn Fn(&Path, &str) -> Result<Rc<Module>> + 'a;

fn text(token: &TokenReference) -> String {
    token.token().to_string()
}

fn number(token: &TokenReference) -> Result<f64> {
    let raw = text(token).replace('_', "");
    let lower = raw.to_lowercase();
    if let Some(hex) = lower.strip_prefix("0x") {
        return Ok(u64::from_str_radix(hex, 16)? as f64);
    }
    if let Some(bin) = lower.strip_prefix("0b") {
        return Ok(u64::from_str_radix(bin, 2)? as f64);
    }
    raw.parse().with_context(|| format!("number {raw}"))
}

fn constant(expression: &Expression, known: &HashMap<String, f64>) -> Option<f64> {
    match expression {
        Expression::Number(token) => number(token).ok(),
        Expression::Parentheses { expression, .. } => constant(expression, known),
        Expression::UnaryOperator { unop: UnOp::Minus(_), expression } => Some(-constant(expression, known)?),
        Expression::Var(Var::Name(name)) => known.get(&text(name)).copied(),
        Expression::BinaryOperator { lhs, binop, rhs } => {
            let (a, b) = (constant(lhs, known)?, constant(rhs, known)?);
            match binop {
                BinOp::Plus(_) => Some(a + b),
                BinOp::Minus(_) => Some(a - b),
                BinOp::Star(_) => Some(a * b),
                BinOp::Slash(_) => Some(a / b),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `name(args)` or `table.name(args)`.
fn plain_call(call: &FunctionCall) -> Option<(Option<String>, String, Vec<&Expression>)> {
    let Prefix::Name(first) = call.prefix() else { return None };
    let suffixes: Vec<&Suffix> = call.suffixes().collect();
    let (table, name, args) = match suffixes.as_slice() {
        [Suffix::Call(Call::AnonymousCall(args))] => (None, text(first), args),
        [Suffix::Index(Index::Dot { name, .. }), Suffix::Call(Call::AnonymousCall(args))] => {
            (Some(text(first)), text(name), args)
        }
        _ => return None,
    };
    match &**args {
        FunctionArgs::Parentheses { arguments, .. } => Some((table, name, arguments.iter().collect())),
        _ => None,
    }
}

fn require_path(expression: &Expression) -> Option<String> {
    let Expression::FunctionCall(call) = expression else { return None };
    let Prefix::Name(name) = call.prefix() else { return None };
    if text(name) != "require" {
        return None;
    }
    let (_, _, args) = plain_call(call)?;
    match args.as_slice() {
        [Expression::String(token)] => {
            let raw = text(token);
            Some(raw.trim_matches(|c| c == '"' || c == '\'').to_string())
        }
        _ => None,
    }
}

impl Module {
    pub fn parse(path: &Path, source: &str) -> Result<Self> {
        let ast = full_moon::parse(source)
            .map_err(|errors| anyhow!("{}: {}", path.display(), errors.first().map(|e| e.to_string()).unwrap_or_default()))?;
        let mut module = Module {
            path: path.to_path_buf(),
            ast: ast.clone(),
            functions: HashMap::new(),
            constants: HashMap::new(),
            requires: HashMap::new(),
            values: HashMap::new(),
        };
        let assigned = assigned_names(ast.nodes());
        let mut twice = HashSet::new();
        for stmt in ast.nodes().stmts() {
            match stmt {
                Stmt::LocalFunction(f) => {
                    module.functions.insert(text(f.name()), f.body().clone());
                }
                Stmt::ConstFunction(f) => {
                    module.functions.insert(text(f.name()), f.body().clone());
                }
                Stmt::FunctionDeclaration(f) if f.name().method_name().is_none() => {
                    let names: Vec<String> = f.name().names().iter().map(text).collect();
                    module.functions.insert(names.join("."), f.body().clone());
                }
                Stmt::LocalAssignment(a) => {
                    for (name, value) in a.names().iter().zip(a.expressions().iter()) {
                        module.bind(text(name), value, &assigned);
                    }
                    // Without a value the end of the statement is that of its last type, which
                    // `end_position` overlooks.
                    let types = a.type_specifiers().flatten().filter_map(|t| t.end_position());
                    let end = stmt.end_position().into_iter().chain(types).map(|p| p.bytes()).max();
                    module.values(end, a.names().iter().map(text), &mut twice);
                }
                Stmt::ConstAssignment(a) => {
                    for (name, value) in a.names().iter().zip(a.expressions().iter()) {
                        module.bind(text(name), value, &assigned);
                    }
                    let end = stmt.end_position().map(|p| p.bytes());
                    module.values(end, a.names().iter().map(text), &mut twice);
                }
                _ => {}
            }
        }
        // Which of two values a function means depends on where it stands: take neither.
        module.values.retain(|name, _| !twice.contains(name) && !module.constants.contains_key(name));
        Ok(module)
    }

    fn values(&mut self, end: Option<usize>, names: impl Iterator<Item = String>, twice: &mut HashSet<String>) {
        let Some(end) = end else { return };
        for name in names {
            if self.values.insert(name.clone(), end).is_some() {
                twice.insert(name);
            }
        }
    }

    /// The top-level values its functions use, by where their statements end. Only modules whose
    /// names are used this way are worth sharing.
    pub fn shares(&self) -> BTreeMap<usize, Vec<String>> {
        let mut used = Used::default();
        for body in self.functions.values() {
            use full_moon::visitors::Visit;
            body.block().visit(&mut used);
        }
        let mut out: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (name, end) in &self.values {
            // A module's functions are called by name, only its values need passing.
            let wanted = if self.requires.contains_key(name) { &used.fields } else { &used.names };
            if wanted.contains(name) {
                out.entry(*end).or_default().push(name.clone());
            }
        }
        for names in out.values_mut() {
            names.sort();
        }
        out
    }

    fn bind(&mut self, name: String, value: &Expression, assigned: &HashSet<String>) {
        if assigned.contains(&name) {
            return;
        }
        if let Some(path) = require_path(value) {
            self.requires.insert(name, path);
        } else if let Some(value) = constant(value, &self.constants) {
            self.constants.insert(name, value);
        }
    }
}

/// Names in a function, and those whose fields it reads.
#[derive(Default)]
struct Used {
    names: HashSet<String>,
    fields: HashSet<String>,
}

impl Visitor for Used {
    fn visit_identifier(&mut self, token: &full_moon::tokenizer::Token) {
        self.names.insert(token.to_string());
    }
    fn visit_var_expression(&mut self, node: &VarExpression) {
        if let Prefix::Name(name) = node.prefix() {
            self.fields.insert(text(name));
        }
    }
}

/// Names assigned (not declared) anywhere in a block.
fn assigned_names(block: &Block) -> HashSet<String> {
    #[derive(Default)]
    struct Find(HashSet<String>);
    impl Visitor for Find {
        fn visit_assignment(&mut self, node: &full_moon::ast::Assignment) {
            for var in node.variables() {
                if let Var::Name(name) = var {
                    self.0.insert(text(name));
                }
            }
        }
        fn visit_compound_assignment(&mut self, node: &full_moon::ast::CompoundAssignment) {
            if let Var::Name(name) = node.lhs() {
                self.0.insert(text(name));
            }
        }
    }
    let mut find = Find::default();
    find.visit_block_dyn(block);
    find.0
}

trait VisitBlock: Visitor + Sized {
    fn visit_block_dyn(&mut self, block: &Block) {
        use full_moon::visitors::Visit;
        block.visit(self);
    }
}
impl<T: Visitor> VisitBlock for T {}

/// The marked loops of a module. Errors are per loop: (line, why it stays Luau).
pub fn sites(module: &Rc<Module>) -> (Vec<Site>, Vec<(usize, anyhow::Error)>) {
    struct Find(Vec<NumericFor>);
    impl Visitor for Find {
        fn visit_numeric_for(&mut self, node: &NumericFor) {
            self.0.push(node.clone());
        }
    }
    let mut find = Find(vec![]);
    find.visit_block_dyn(module.ast.nodes());
    let (mut out, mut errors) = (vec![], vec![]);
    for node in find.0 {
        let Some(flags) = pragma(node.for_token()) else { continue };
        let line = node.for_token().token().start_position().line();
        match site(module, node, &flags, line) {
            Ok(site) => out.push(site),
            Err(error) => errors.push((line, error)),
        }
    }
    (out, errors)
}

/// The words after `--@gpu` in the comment right above a loop.
fn pragma(token: &TokenReference) -> Option<Vec<String>> {
    token.leading_trivia().filter_map(|trivia| match trivia.token_type() {
        TokenType::SingleLineComment { comment } => {
            let rest = comment.trim().strip_prefix("@gpu")?;
            Some(rest.split_whitespace().map(str::to_string).collect())
        }
        _ => None,
    }).last()
}

fn site(module: &Rc<Module>, node: NumericFor, flags: &[String], line: usize) -> Result<Site> {
    let mut depth = 1;
    let (mut fast, mut later) = (false, false);
    for flag in flags {
        match flag.as_str() {
            "fast" => fast = true,
            "async" => later = true,
            other => depth = other.parse().map_err(|_| anyhow!("unknown --@gpu option {other}"))?,
        }
    }
    let loops = nest(&node, depth)?;
    let mut seen = HashSet::new();
    for l in &loops {
        if l.step().is_some() {
            bail!("a --@gpu loop cannot have a step yet");
        }
        for bound in [l.start(), l.end()] {
            if names_in(bound).iter().any(|n| seen.contains(n)) {
                bail!("the bounds of a nested --@gpu loop cannot use the outer loop's variable");
            }
        }
        seen.insert(text(l.index_variable()));
    }
    let inner = loops.last().unwrap();
    let mut free =
        Free { module, bound: vec![seen], out: BTreeMap::new(), calls: vec![], totals: vec![], helper: false };
    free.block(inner.block())?;
    let totals = free.totals;
    for name in totals.iter().flat_map(|t| &t.names) {
        if free.out.keys().any(|value| value.root == *name) {
            bail!("a --@gpu loop cannot assign `{name}`, which is declared outside it, and also read it");
        }
        if later {
            bail!("an async --@gpu loop cannot assign `{name}`, which is declared outside it");
        }
    }
    let captures = free.out.into_keys().collect();
    let calls = free.calls;
    Ok(Site { module: module.clone(), depth, fast, later, line, totals, captures, calls, node })
}

/// The function a call names: its module and its name there. None: one of Luau's own.
fn target(module: &Rc<Module>, (table, name): &Called, resolver: &Resolver) -> Result<Option<(Rc<Module>, String)>> {
    Ok(Some(match table {
        None => (module.clone(), name.clone()),
        Some(t) if LIBRARIES.contains(&t.as_str()) || vectors_builtin(module, t) => return Ok(None),
        Some(t) => match module.requires.get(t) {
            Some(path) => {
                let module = resolver(&module.path, path)?;
                // Functions of a module table go by the name it has in its own file.
                let key = module
                    .functions
                    .keys()
                    .find(|k| k.rsplit_once('.').is_some_and(|(_, last)| last == name))
                    .cloned()
                    .with_context(|| format!("{t}.{name} was not found"))?;
                (module, key)
            }
            None => (module.clone(), format!("{t}.{name}")),
        },
    }))
}

/// The top-level values that the helpers of a loop use.
pub fn shared(site: &Site, resolver: &Resolver) -> Result<Vec<Shared>> {
    let mut out = std::collections::BTreeSet::new();
    let mut seen = HashSet::new();
    let mut left: Vec<(Rc<Module>, Called)> = site.calls.iter().map(|c| (site.module.clone(), c.clone())).collect();
    while let Some((module, call)) = left.pop() {
        let Some((module, name)) = target(&module, &call, resolver)? else { continue };
        if !seen.insert((module.path.clone(), name.clone())) {
            continue;
        }
        // Writing the kernel says what is wrong with a function that is missing.
        let Some(body) = module.functions.get(&name) else { continue };
        let parameters = body
            .parameters()
            .iter()
            .filter_map(|p| match p {
                Parameter::Name(token) => Some(text(token)),
                _ => None,
            })
            .collect();
        let mut free = Free { module: &module, bound: vec![parameters], out: BTreeMap::new(), calls: vec![], totals: vec![], helper: true };
        free.block(body.block()).with_context(|| format!("in {name}"))?;
        let from = body.parameters_parentheses().tokens().0.token().start_position().bytes();
        for value in free.out.into_keys() {
            if module.values.get(&value.root).is_some_and(|end| *end <= from) {
                out.insert(Shared { module: module.path.clone(), value });
            }
        }
        left.extend(free.calls.into_iter().map(|c| (module.clone(), c)));
    }
    Ok(out.into_iter().collect())
}

pub fn nest(node: &NumericFor, depth: usize) -> Result<Vec<&NumericFor>> {
    let mut loops = vec![node];
    while loops.len() < depth {
        let block = loops.last().unwrap().block();
        let mut stmts = block.stmts();
        match (stmts.next(), stmts.next(), block.last_stmt()) {
            (Some(Stmt::NumericFor(inner)), None, None) => loops.push(inner),
            _ => bail!("--@gpu {depth} needs {depth} loops directly inside each other"),
        }
    }
    Ok(loops)
}

fn names_in(expression: &Expression) -> HashSet<String> {
    struct Find(HashSet<String>);
    impl Visitor for Find {
        fn visit_identifier(&mut self, token: &full_moon::tokenizer::Token) {
            self.0.insert(token.to_string());
        }
    }
    use full_moon::visitors::Visit;
    let mut find = Find(HashSet::new());
    expression.visit(&mut find);
    find.0
}

const LIBRARIES: [&str; 3] = ["math", "bit32", "buffer"];

/// Tables of vector functions, unless the script has its own by that name.
const VECTOR_TABLES: [&str; 3] = ["Vector3", "Vector2", "vector"];

fn vectors_builtin(module: &Module, table: &str) -> bool {
    VECTOR_TABLES.contains(&table)
        && !module.requires.contains_key(table)
        && !module.values.contains_key(table)
        && !module.constants.contains_key(table)
        && !module.functions.keys().any(|k| k.starts_with(&format!("{table}.")))
}

/// `Vector3.zero` and the like.
fn vector_constant(text: &str) -> Option<(&'static str, [f32; 3])> {
    let (table, name) = text.trim().split_once('.')?;
    let value = match (table, name) {
        ("Vector3" | "Vector2" | "vector", "zero") => [0.0, 0.0, 0.0],
        ("Vector3" | "vector", "one") => [1.0, 1.0, 1.0],
        ("Vector2", "one") => [1.0, 1.0, 0.0],
        ("Vector3" | "Vector2", "xAxis") => [1.0, 0.0, 0.0],
        ("Vector3" | "Vector2", "yAxis") => [0.0, 1.0, 0.0],
        ("Vector3", "zAxis") => [0.0, 0.0, 1.0],
        _ => return None,
    };
    let table = VECTOR_TABLES.iter().find(|t| **t == table)?;
    Some((table, value))
}

fn vector_literal(v: [f32; 3]) -> String {
    format!("v3({:?}f, {:?}f, {:?}f)", v[0], v[1], v[2])
}

/// A number as Luau makes a vector part of it: double, then float.
fn float_of(part: &(String, Ty)) -> Result<String> {
    if !part.1.numeric() {
        bail!("a vector part must be a number");
    }
    Ok(format!("((float)(double)({}))", part.0))
}

/// The arguments of a call in parentheses.
fn arguments(args: &FunctionArgs) -> Option<Vec<&Expression>> {
    match args {
        FunctionArgs::Parentheses { arguments, .. } => Some(arguments.iter().collect()),
        _ => None,
    }
}

/// Finds the outside values a loop body reads.
struct Free<'a> {
    module: &'a Module,
    bound: Vec<HashSet<String>>,
    out: BTreeMap<Outside, ()>,
    calls: Vec<Called>,
    totals: Vec<Total>,
    /// In a function, which may return.
    helper: bool,
}

impl Free<'_> {
    fn outside(&mut self, value: Outside) {
        if !self.bound.iter().any(|scope| scope.contains(&value.root)) {
            self.out.insert(value, ());
        }
    }
    fn declare(&mut self, name: String) {
        self.bound.last_mut().unwrap().insert(name);
    }
    fn block(&mut self, block: &Block) -> Result<()> {
        self.bound.push(HashSet::new());
        for stmt in block.stmts() {
            self.stmt(stmt)?;
        }
        if let Some(LastStmt::Return(r)) = block.last_stmt() {
            if !self.helper {
                bail!("a --@gpu loop cannot return");
            }
            for e in r.returns() {
                self.expression(e)?;
            }
        }
        self.bound.pop();
        Ok(())
    }
    /// Whether it is a step of a total.
    fn step(&mut self, stmt: &Stmt) -> Result<bool> {
        let Some(step) = step(stmt) else { return Ok(false) };
        let outside = |name: &String| !self.bound.iter().any(|scope| scope.contains(name));
        if self.helper || !step.total.names.iter().all(outside) {
            return Ok(false);
        }
        for e in step.conditions.iter().chain(&step.values) {
            self.expression(e)?;
        }
        if !self.totals.contains(&step.total) {
            if let Some(name) = step.total.names.iter().find(|n| self.totals.iter().any(|t| t.names.contains(n))) {
                bail!("a --@gpu loop assigns `{name}`, which is declared outside it, in two ways");
            }
            self.totals.push(step.total);
        }
        Ok(true)
    }
    fn stmt(&mut self, stmt: &Stmt) -> Result<()> {
        if self.step(stmt)? {
            return Ok(());
        }
        match stmt {
            Stmt::LocalAssignment(a) => {
                for e in a.expressions() {
                    self.expression(e)?;
                }
                for n in a.names() {
                    self.declare(text(n));
                }
            }
            Stmt::ConstAssignment(a) => {
                for e in a.expressions() {
                    self.expression(e)?;
                }
                for n in a.names() {
                    self.declare(text(n));
                }
            }
            Stmt::Assignment(a) => {
                for e in a.expressions() {
                    self.expression(e)?;
                }
                for v in a.variables() {
                    self.target(v)?;
                }
            }
            Stmt::CompoundAssignment(a) => {
                self.expression(a.rhs())?;
                self.target(a.lhs())?;
            }
            Stmt::FunctionCall(c) => self.call(c)?,
            Stmt::Do(d) => self.block(d.block())?,
            Stmt::If(i) => {
                self.expression(i.condition())?;
                self.block(i.block())?;
                for e in i.else_if().into_iter().flatten() {
                    self.expression(e.condition())?;
                    self.block(e.block())?;
                }
                if let Some(b) = i.else_block() {
                    self.block(b)?;
                }
            }
            Stmt::While(w) => {
                self.expression(w.condition())?;
                self.block(w.block())?;
            }
            Stmt::NumericFor(f) => {
                self.expression(f.start())?;
                self.expression(f.end())?;
                if let Some(s) = f.step() {
                    self.expression(s)?;
                }
                self.bound.push(HashSet::from([text(f.index_variable())]));
                self.block(f.block())?;
                self.bound.pop();
            }
            other => bail!("not supported in a --@gpu loop: {}", first_line(other)),
        }
        Ok(())
    }
    /// `a:Method(b).Field` and other chains of fields and calls, as vectors have them.
    fn chain(&mut self, prefix: &Prefix, suffixes: Vec<&Suffix>) -> Result<()> {
        match prefix {
            Prefix::Name(name) => {
                let name = text(name);
                if self.module.functions.contains_key(&name) {
                    bail!("use the result of {name}() through a local: `local v = {name}(x)`, then v.X");
                }
                if !vectors_builtin(self.module, &name) {
                    self.outside(Outside { root: name, fields: vec![] });
                }
            }
            Prefix::Expression(e) => self.expression(e)?,
            _ => bail!("not supported in a --@gpu loop: {}", prefix.to_string().trim()),
        }
        for suffix in suffixes {
            match suffix {
                Suffix::Index(Index::Dot { .. }) => {}
                Suffix::Index(Index::Brackets { expression, .. }) => self.expression(expression)?,
                Suffix::Call(Call::AnonymousCall(args)) => {
                    for arg in arguments(args).context("only calls with (...) are supported")? {
                        self.expression(arg)?;
                    }
                }
                Suffix::Call(Call::MethodCall(m)) => {
                    for arg in arguments(m.args()).context("only calls with (...) are supported")? {
                        self.expression(arg)?;
                    }
                }
                _ => bail!("not supported in a --@gpu loop: {}", suffix.to_string().trim()),
            }
        }
        Ok(())
    }
    fn target(&mut self, var: &Var) -> Result<()> {
        let Var::Name(name) = var else { bail!("a --@gpu loop cannot write tables, only buffers") };
        let name = text(name);
        if !self.bound.iter().any(|scope| scope.contains(&name)) {
            bail!("a --@gpu loop cannot assign `{name}`, which is declared outside it");
        }
        Ok(())
    }
    fn call(&mut self, call: &FunctionCall) -> Result<()> {
        let Some((table, name, args)) = plain_call(call) else {
            return self.chain(call.prefix(), call.suffixes().collect());
        };
        self.calls.push((table.clone(), name));
        if let Some(table) = &table
            && !LIBRARIES.contains(&table.as_str())
            && !vectors_builtin(self.module, table)
            && !self.module.requires.contains_key(table)
            && !self.module.functions.keys().any(|k| k.starts_with(&format!("{table}.")))
        {
            bail!("unknown table `{table}` in a call: {}", first_line(call));
        }
        for arg in args {
            self.expression(arg)?;
        }
        Ok(())
    }
    fn expression(&mut self, expression: &Expression) -> Result<()> {
        match expression {
            Expression::BinaryOperator { lhs, rhs, .. } => {
                self.expression(lhs)?;
                self.expression(rhs)
            }
            Expression::Parentheses { expression, .. }
            | Expression::UnaryOperator { expression, .. }
            | Expression::TypeAssertion { expression, .. } => self.expression(expression),
            Expression::FunctionCall(call) => self.call(call),
            Expression::IfExpression(i) => {
                self.expression(i.condition())?;
                self.expression(i.if_expression())?;
                for e in i.else_if_expressions().into_iter().flatten() {
                    self.expression(e.condition())?;
                    self.expression(e.expression())?;
                }
                self.expression(i.else_expression())
            }
            Expression::Var(Var::Name(name)) => {
                self.outside(Outside { root: text(name), fields: vec![] });
                Ok(())
            }
            Expression::Number(_) | Expression::Symbol(_) => Ok(()),
            Expression::Var(Var::Expression(e)) if library_value(&e.to_string()).is_some() => Ok(()),
            Expression::Var(Var::Expression(e))
                if vector_constant(&e.to_string()).is_some_and(|(t, _)| vectors_builtin(self.module, t)) =>
            {
                Ok(())
            }
            Expression::Var(Var::Expression(e)) => match path(e) {
                Some((value, _)) if vectors_builtin(self.module, &value.root) => {
                    self.chain(e.prefix(), e.suffixes().collect())
                }
                Some((value, index)) => {
                    self.outside(value);
                    index.map_or(Ok(()), |index| self.expression(index))
                }
                None => self.chain(e.prefix(), e.suffixes().collect()),
            },
            other => bail!("not supported in a --@gpu loop: {}", first_line(other)),
        }
    }
}

/// `name.field.field`, then perhaps `[index]`.
fn path(e: &VarExpression) -> Option<(Outside, Option<&Expression>)> {
    let Prefix::Name(name) = e.prefix() else { return None };
    let mut value = Outside { root: text(name), fields: vec![] };
    let mut index = None;
    for suffix in e.suffixes() {
        match suffix {
            _ if index.is_some() => return None,
            Suffix::Index(Index::Dot { name, .. }) => value.fields.push(text(name)),
            Suffix::Index(Index::Brackets { expression, .. }) => index = Some(&**expression),
            _ => return None,
        }
    }
    Some((value, index))
}

fn library_value(text: &str) -> Option<&'static str> {
    match text.trim() {
        "math.pi" => Some("3.141592653589793"),
        "math.huge" => Some("HUGE"),
        _ => None,
    }
}

/// The first line of a piece of code, and the line of the file it is on.
fn first_line(node: &(impl ToString + Node)) -> String {
    let code = node.to_string().trim().lines().next().unwrap_or_default().to_string();
    match node.start_position() {
        Some(at) => format!("`{code}` (line {})", at.line()),
        None => format!("`{code}`"),
    }
}

struct Function {
    c_name: String,
    returns: Vec<Ty>,
    writes: Vec<bool>,
}

/// Writes the kernel for a site, given the bits of each loop variable and the kind of each capture.
/// `check`: the kernel notes who touches which byte (see `CHECKS`).
pub fn kernel(site: &Site, shared: &[Shared], widths: &[u8], kinds: &[Ty], check: bool, resolver: &Resolver) -> Result<Kernel> {
    let shares: HashMap<Shared, (String, Ty)> = shared
        .iter()
        .zip(&kinds[site.captures.len()..])
        .enumerate()
        .map(|(i, (value, kind))| (value.clone(), (format!("SH{i}"), *kind)))
        .collect();
    let mut gen_ = Gen {
        resolver,
        shares: &shares,
        written: HashSet::new(),
        done: HashMap::new(),
        active: vec![],
        functions: String::new(),
        next: 0,
        fast: site.fast,
        totals: &site.totals,
        slots: vec![],
    };
    let loops = nest(&site.node, site.depth)?;
    let body = loops.last().unwrap().block();
    let reassigned = assigned_names(body);
    let mut scope = Scope::new(site.module.clone(), reassigned);
    let mut params = String::from("i64 count, i64 *error");
    if !site.totals.is_empty() {
        params.push_str(", double *totals");
    }
    let mut prologue = String::new();
    for (i, _) in loops.iter().enumerate() {
        write!(params, ", i64 from{i}, i64 size{i}")?;
    }
    let mut fields = String::new();
    let outside = site.captures.iter().map(|c| c.c()).chain((0..shared.len()).map(|i| format!("SH{i}")));
    for (i, (c, kind)) in outside.zip(kinds).enumerate() {
        match kind {
            Ty::Buf if check => {
                write!(params, ", u8 *{c}_p, i64 {c}_n, i64 *{c}_w, i64 *{c}_r")?;
                writeln!(prologue, "\tBuf {c} = {{ {c}_p, {c}_n, error, {c}_w, {c}_r, at }};")?;
            }
            Ty::Buf => {
                write!(params, ", u8 *{c}_p, i64 {c}_n")?;
                writeln!(prologue, "\tBuf {c} = {{ {c}_p, {c}_n, error }};")?;
            }
            Ty::Table => {
                write!(params, ", double *{c}_p, i64 {c}_n")?;
                writeln!(prologue, "\tTable {c} = {{ {c}_p, {c}_n, error }};")?;
            }
            Ty::Num | Ty::Wide => {
                write!(params, ", double {c}_v")?;
                writeln!(prologue, "\treal {c} = (real){c}_v;")?;
            }
            Ty::Vec => {
                write!(params, ", double {c}_x, double {c}_y, double {c}_z")?;
                writeln!(prologue, "	V3 {c} = v3((float){c}_x, (float){c}_y, (float){c}_z);")?;
            }
            Ty::Int(_) | Ty::Bool => {
                write!(params, ", i64 {c}_v")?;
                writeln!(prologue, "\t{} {c} = ({}){c}_v;", kind.c(), kind.c())?;
            }
        }
        match site.captures.get(i) {
            Some(value) => scope.declare(&value.name(), Local { c, ty: *kind, capture: true }),
            None => writeln!(fields, "\t{} {c};", kind.c())?,
        }
    }
    let list: Vec<String> = (0..shared.len()).map(|i| format!("SH{i}")).collect();
    writeln!(prologue, "\tEnv E = {{ {} }};", if list.is_empty() { "0".into() } else { list.join(", ") })?;
    if fields.is_empty() {
        fields.push_str("\tint none;\n");
    }
    // Innermost varies fastest, like the Luau loops.
    writeln!(prologue, "\ti64 rest = at;")?;
    for (i, l) in loops.iter().enumerate().rev() {
        let name = text(l.index_variable());
        let c = scope.fresh(&name);
        writeln!(prologue, "\ti64 {c} = from{i} + rest % size{i}; rest /= size{i};")?;
        let ty = if scope.reassigned.contains(&name) { Ty::Num } else { Ty::Int(widths[i]) };
        if ty == Ty::Num {
            writeln!(prologue, "\treal {c}_r = (real){c};")?;
            scope.declare(&name, Local { c: format!("{c}_r"), ty, capture: false });
        } else {
            scope.declare(&name, Local { c, ty, capture: false });
        }
    }
    let mut code = String::new();
    gen_.block(body, &mut scope, &mut code, 1, true)?;
    let mut written = scope.written();
    written.extend(gen_.written);
    let names = site.captures.iter().map(|c| c.c()).chain(list);
    let writes = names.map(|c| written.contains(&c)).collect();
    if !gen_.slots.is_empty() {
        let mut around = String::new();
        for (i, (total, _)) in gen_.slots.iter().enumerate() {
            // Adding -0 changes nothing, and no number is less or greater than NaN.
            let none = if site.totals[*total].kind == TotalKind::Add { "-0.0" } else { "nan(\"\")" };
            writeln!(around, "\tdouble T{i} = {none};")?;
        }
        write!(around, "\tdo {{\n{code}\t}} while (0);\n")?;
        for i in 0..gen_.slots.len() {
            writeln!(around, "\ttotals[{i} * count + at] = T{i};")?;
        }
        code = around;
    }
    let source = format!(
        "{PRELUDE_HEAD}typedef {} real;\n{}{PRELUDE}\nstruct Env {{\n{fields}}};\n{}\nextern \"C\" __global__ void kernel({params}) {{\n\ti64 at = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n\tif (at >= count) return;\n{prologue}{code}}}\n",
        if site.fast { "float" } else { "double" },
        if check { CHECKS } else { UNCHECKED },
        gen_.functions
    );
    Ok(Kernel { source, writes, slots: gen_.slots })
}

#[derive(Clone)]
struct Local {
    c: String,
    ty: Ty,
    capture: bool,
}

struct Scope {
    module: Rc<Module>,
    names: Vec<HashMap<String, Local>>,
    reassigned: HashSet<String>,
    /// C expressions of the buffers written.
    written: Vec<String>,
    /// What the locals that hold buffers were given.
    held: HashMap<String, Vec<String>>,
    returns: Option<Vec<Ty>>,
    /// Function bodies are written twice: the first time to learn the return types.
    counter: usize,
}

impl Scope {
    fn new(module: Rc<Module>, reassigned: HashSet<String>) -> Self {
        Scope { module, names: vec![HashMap::new()], reassigned, written: vec![], held: HashMap::new(), returns: None, counter: 0 }
    }
    fn fresh(&mut self, name: &str) -> String {
        self.counter += 1;
        format!("v{}_{name}", self.counter)
    }
    fn declare(&mut self, name: &str, local: Local) {
        self.names.last_mut().unwrap().insert(name.to_string(), local);
    }
    /// Every name a written buffer may have come from.
    fn written(&self) -> HashSet<String> {
        let mut out = HashSet::new();
        let mut left: Vec<&String> = self.written.iter().collect();
        while let Some(c) = left.pop() {
            for name in c.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_') {
                if !name.is_empty() && out.insert(name.to_string()) {
                    left.extend(self.held.get(name).into_iter().flatten());
                }
            }
        }
        out
    }
    fn find(&self, name: &str) -> Option<&Local> {
        self.names.iter().rev().find_map(|scope| scope.get(name))
    }
}

type Key = (PathBuf, String, Vec<Ty>);

struct Gen<'a> {
    resolver: &'a Resolver<'a>,
    shares: &'a HashMap<Shared, (String, Ty)>,
    /// The shared buffers that helpers write.
    written: HashSet<String>,
    done: HashMap<Key, Rc<Function>>,
    active: Vec<Key>,
    functions: String,
    next: usize,
    fast: bool,
    totals: &'a [Total],
    /// See `Kernel`.
    slots: Vec<(usize, usize)>,
}

fn tabs(depth: usize) -> String {
    "\t".repeat(depth)
}

impl Gen<'_> {
    fn block(&mut self, block: &Block, scope: &mut Scope, out: &mut String, depth: usize, top: bool) -> Result<()> {
        scope.names.push(HashMap::new());
        for stmt in block.stmts() {
            self.stmt(stmt, scope, out, depth)?;
        }
        let t = tabs(depth);
        match block.last_stmt() {
            None => {}
            Some(LastStmt::Break(_)) => {
                if top {
                    bail!("a --@gpu loop cannot break: its iterations run at once");
                }
                writeln!(out, "{t}break;")?
            }
            // The kernel body is one iteration, so leaving it is the next iteration.
            Some(LastStmt::Continue(_)) => {
                let leave = match (top, self.totals.is_empty()) {
                    (true, true) => "return",
                    (true, false) => "break",
                    _ => "continue",
                };
                writeln!(out, "{t}{leave};")?
            }
            Some(LastStmt::Return(r)) => self.give_back(r.returns().iter().collect(), scope, out, &t)?,
            Some(_) => bail!("unsupported last statement"),
        }
        scope.names.pop();
        Ok(())
    }

    fn give_back(&mut self, values: Vec<&Expression>, scope: &mut Scope, out: &mut String, t: &str) -> Result<()> {
        let mut parts = vec![];
        if let [Expression::FunctionCall(call)] = values.as_slice()
            && let Some((c, returns, _)) = self.multi(call, scope)?
        {
            for (i, ty) in returns.iter().enumerate() {
                parts.push((if returns.len() == 1 { c.clone() } else { format!("{c}.r{i}") }, *ty));
            }
        } else {
            for value in values {
                parts.push(self.expression(value, scope)?);
            }
        }
        let kinds: Vec<Ty> = parts.iter().map(|p| p.1).collect();
        let joined = match &scope.returns {
            None => kinds,
            Some(old) if old.len() == kinds.len() => {
                old.iter().zip(&kinds).map(|(a, b)| a.join(*b)).collect::<Result<_>>()?
            }
            Some(_) => bail!("a helper returns a different number of values in different places"),
        };
        scope.returns = Some(joined);
        let list: Vec<String> = parts.into_iter().map(|p| p.0).collect();
        match list.len() {
            0 => writeln!(out, "{t}return;")?,
            1 => writeln!(out, "{t}return {};", list[0])?,
            _ => writeln!(out, "{t}return {{ {} }};", list.join(", "))?,
        }
        Ok(())
    }

    /// Whether it is a step of a total, which is then written.
    fn step(&mut self, stmt: &Stmt, scope: &mut Scope, out: &mut String, t: &str) -> Result<bool> {
        let Some(step) = step(stmt) else { return Ok(false) };
        let Some(total) = self.totals.iter().position(|t| *t == step.total) else { return Ok(false) };
        if !self.active.is_empty() || step.total.names.iter().any(|n| scope.find(n).is_some()) {
            return Ok(false);
        }
        let mut values = vec![];
        for (name, value) in step.total.names.iter().zip(&step.values) {
            let (c, ty) = self.expression(value, scope)?;
            if !ty.numeric() {
                bail!("`{name}` is declared outside the loop and given {ty:?}; it can only be given numbers");
            }
            values.push(c);
        }
        // Sums of single steps must come in their order, so each has a place of its own.
        let apart = step.total.kind == TotalKind::Add && !self.fast;
        if apart && scope.in_loop() {
            bail!("`{}` is added to in an inner loop: add to a local there and once to it, or mark the loop fast", step.total.names[0]);
        }
        let found = self.slots.iter().position(|s| s.0 == total).filter(|_| !apart);
        let at = found.unwrap_or_else(|| {
            self.slots.extend((0..values.len()).map(|part| (total, part)));
            self.slots.len() - values.len()
        });
        match step.total.kind {
            TotalKind::Add => writeln!(out, "{t}T{at} {}= (double)({});", if step.negative { "-" } else { "+" }, values[0])?,
            TotalKind::Best { greater, equal } => {
                let conditions =
                    step.conditions.iter().map(|c| self.condition(c, scope)).collect::<Result<Vec<_>>>()?.join(" && ");
                let op = if greater { ">" } else { "<" };
                let op = if equal { format!("{op}=") } else { op.to_string() };
                let new = scope.fresh("new");
                write!(out, "{t}")?;
                if !conditions.is_empty() {
                    write!(out, "if ({conditions}) ")?;
                }
                write!(out, "{{ double {new} = (double)({}); if ({new} {op} T{at} || T{at} != T{at}) {{ T{at} = {new};", values[0])?;
                for (part, value) in values.iter().enumerate().skip(1) {
                    write!(out, " T{} = (double)({value});", at + part)?;
                }
                writeln!(out, " }} }}")?;
            }
        }
        Ok(true)
    }

    fn stmt(&mut self, stmt: &Stmt, scope: &mut Scope, out: &mut String, depth: usize) -> Result<()> {
        let t = tabs(depth);
        if self.step(stmt, scope, out, &t)? {
            return Ok(());
        }
        match stmt {
            Stmt::LocalAssignment(a) => {
                let names = a.names().iter().map(text).collect::<Vec<_>>();
                self.locals(&names, a.expressions().iter().collect(), scope, out, &t)?
            }
            Stmt::ConstAssignment(a) => {
                let names = a.names().iter().map(text).collect::<Vec<_>>();
                self.locals(&names, a.expressions().iter().collect(), scope, out, &t)?
            }
            Stmt::Assignment(a) => {
                let names = a
                    .variables()
                    .iter()
                    .map(|v| match v {
                        Var::Name(n) => Ok(text(n)),
                        _ => bail!("only buffers can be written, not tables"),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let values = self.values(a.expressions().iter().collect(), names.len(), scope, out, &t)?;
                let single = names.len() == 1;
                let mut staged = vec![];
                for (name, (c, ty)) in names.iter().zip(values) {
                    let local = self.writable(name, ty, scope)?;
                    if ty == Ty::Buf {
                        scope.held.entry(local.clone()).or_default().push(c.clone());
                    }
                    if single {
                        writeln!(out, "{t}{local} = {c};")?;
                    } else {
                        // All right sides are worked out before any is assigned.
                        let temp = scope.fresh("t");
                        writeln!(out, "{t}{} {temp} = {c};", ty.c())?;
                        staged.push((local, temp));
                    }
                }
                for (local, temp) in staged {
                    writeln!(out, "{t}{local} = {temp};")?;
                }
            }
            Stmt::CompoundAssignment(a) => {
                let Var::Name(name) = a.lhs() else { bail!("only buffers can be written, not tables") };
                let name = text(name);
                let left = scope.find(&name).cloned().with_context(|| format!("unknown name {name}"))?;
                let right = self.expression(a.rhs(), scope)?;
                let op = match a.compound_operator() {
                    CompoundOp::PlusEqual(_) => "+",
                    CompoundOp::MinusEqual(_) => "-",
                    CompoundOp::StarEqual(_) => "*",
                    CompoundOp::SlashEqual(_) => "/",
                    CompoundOp::DoubleSlashEqual(_) => "//",
                    CompoundOp::PercentEqual(_) => "%",
                    CompoundOp::CaretEqual(_) => "^",
                    other => bail!("unsupported operator {other}"),
                };
                let (c, ty) = arithmetic(op, (left.c.clone(), left.ty), right, None, self.fast)?;
                let local = self.writable(&name, ty, scope)?;
                writeln!(out, "{t}{local} = {c};")?;
            }
            Stmt::FunctionCall(call) => {
                let c = match self.multi(call, scope)? {
                    Some((c, _, _)) => c,
                    None => self.builtin(call, scope)?.0,
                };
                writeln!(out, "{t}{c};")?;
            }
            Stmt::Do(d) => {
                writeln!(out, "{t}{{")?;
                self.inner(d.block(), scope, out, depth)?;
                writeln!(out, "{t}}}")?;
            }
            Stmt::If(i) => {
                if i.binding().is_some() {
                    bail!("`if local` is not supported yet");
                }
                writeln!(out, "{t}if ({}) {{", self.condition(i.condition(), scope)?)?;
                self.inner(i.block(), scope, out, depth)?;
                for e in i.else_if().into_iter().flatten() {
                    writeln!(out, "{t}}} else if ({}) {{", self.condition(e.condition(), scope)?)?;
                    self.inner(e.block(), scope, out, depth)?;
                }
                if let Some(b) = i.else_block() {
                    writeln!(out, "{t}}} else {{")?;
                    self.inner(b, scope, out, depth)?;
                }
                writeln!(out, "{t}}}")?;
            }
            Stmt::While(w) => {
                writeln!(out, "{t}while ({}) {{", self.condition(w.condition(), scope)?)?;
                self.looped(w.block(), scope, out, depth)?;
                writeln!(out, "{t}}}")?;
            }
            Stmt::NumericFor(f) => {
                let start = self.expression(f.start(), scope)?;
                let end = self.expression(f.end(), scope)?;
                let step = f.step().map(|s| self.expression(s, scope)).transpose()?;
                let step_constant = match f.step() {
                    None => Some(1.0),
                    Some(s) => constant(s, &scope.module.constants),
                };
                let Some(step_value) = step_constant.filter(|s| *s != 0.0) else {
                    bail!("an inner loop's step must be a constant");
                };
                let step = step.map(|s| s.0).unwrap_or("1".into());
                if !start.1.numeric() || !end.1.numeric() {
                    bail!("loop bounds must be numbers");
                }
                let name = text(f.index_variable());
                let ty = match (start.1, end.1) {
                    (Ty::Int(a), Ty::Int(b)) if step_value.fract() == 0.0 => Ty::Int(a.max(b)),
                    (Ty::Int(a), Ty::Num) if step_value.fract() == 0.0 => Ty::Int(a.max(53)),
                    _ => Ty::Num,
                };
                let (counter, limit) = (scope.fresh("i"), scope.fresh("end"));
                let compare = if step_value > 0.0 { "<=" } else { ">=" };
                writeln!(out, "{t}{} {limit} = {};", end.1.c(), end.0)?;
                writeln!(
                    out,
                    "{t}for ({} {counter} = {}; {counter} {compare} {limit}; {counter} += {step}) {{",
                    ty.c(),
                    start.0
                )?;
                // The body sees a copy, so assigning the loop variable does not move the loop.
                let own = if scope.reassigned.contains(&name) { Ty::Num } else { ty };
                let c = scope.fresh(&name);
                writeln!(out, "{t}\t{} {c} = {counter};", own.c())?;
                scope.names.push(HashMap::new());
                scope.declare(&name, Local { c, ty: own, capture: false });
                self.looped(f.block(), scope, out, depth)?;
                scope.names.pop();
                writeln!(out, "{t}}}")?;
            }
            other => bail!("not supported on the GPU: {}", first_line(other)),
        }
        Ok(())
    }

    /// A block that is not a loop body: `break`/`continue` belong to the loop around it.
    fn inner(&mut self, block: &Block, scope: &mut Scope, out: &mut String, depth: usize) -> Result<()> {
        let top = !scope.in_loop();
        self.block(block, scope, out, depth + 1, top)
    }

    fn looped(&mut self, block: &Block, scope: &mut Scope, out: &mut String, depth: usize) -> Result<()> {
        scope.names.push(HashMap::from([(IN_LOOP.to_string(), Local { c: String::new(), ty: Ty::Bool, capture: false })]));
        self.block(block, scope, out, depth + 1, false)?;
        scope.names.pop();
        Ok(())
    }

    fn writable(&self, name: &str, ty: Ty, scope: &Scope) -> Result<String> {
        let local = scope.find(name).with_context(|| format!("cannot assign `{name}`, it is not local to the loop"))?;
        if local.capture {
            bail!("cannot assign `{name}`, which is declared outside the loop");
        }
        if local.ty != ty && !(matches!(local.ty, Ty::Num | Ty::Wide) && ty.numeric()) {
            bail!("`{name}` holds {:?} and is given {ty:?}", local.ty);
        }
        Ok(local.c.clone())
    }

    /// Exactly `want` values from an expression list (a last call may give several).
    fn values(
        &mut self,
        list: Vec<&Expression>,
        want: usize,
        scope: &mut Scope,
        out: &mut String,
        t: &str,
    ) -> Result<Vec<(String, Ty)>> {
        if list.len() == 1
            && want > 1
            && let Expression::FunctionCall(call) = list[0]
        {
            let (c, returns, name) = self.multi(call, scope)?.context("this call gives one value")?;
            if returns.len() < want {
                bail!("{} gives {} values, {want} wanted", first_line(call), returns.len());
            }
            let temp = scope.fresh("m");
            writeln!(out, "{t}{name}_r {temp} = {c};")?;
            return Ok((0..want).map(|i| (format!("{temp}.r{i}"), returns[i])).collect());
        }
        if list.len() != want {
            bail!("{want} values wanted, {} given", list.len());
        }
        list.into_iter().map(|e| self.expression(e, scope)).collect()
    }

    fn locals(
        &mut self,
        names: &[String],
        list: Vec<&Expression>,
        scope: &mut Scope,
        out: &mut String,
        t: &str,
    ) -> Result<()> {
        if list.is_empty() {
            // Declared without a value: only usable as a number set before it is read.
            for name in names {
                let c = scope.fresh(name);
                writeln!(out, "{t}real {c} = 0;")?;
                scope.declare(name, Local { c, ty: Ty::Num, capture: false });
            }
            return Ok(());
        }
        let values = self.values(list, names.len(), scope, out, t)?;
        let mut made = vec![];
        for (name, (value, ty)) in names.iter().zip(values) {
            // A whole number that is assigned again may stop being whole.
            let ty = if ty.numeric() && scope.reassigned.contains(name) { Ty::Num } else { ty };
            let c = scope.fresh(name);
            writeln!(out, "{t}{} {c} = {value};", ty.c())?;
            if ty == Ty::Buf {
                scope.held.entry(c.clone()).or_default().push(value);
            }
            made.push((name, Local { c, ty, capture: false }));
        }
        for (name, local) in made {
            scope.declare(name, local);
        }
        Ok(())
    }

    fn condition(&mut self, expression: &Expression, scope: &mut Scope) -> Result<String> {
        let (c, ty) = self.expression(expression, scope)?;
        if ty != Ty::Bool {
            bail!("a condition must be true or false: {}", first_line(expression));
        }
        Ok(c)
    }

    fn expression(&mut self, expression: &Expression, scope: &mut Scope) -> Result<(String, Ty)> {
        match expression {
            Expression::Number(token) => Ok(literal(number(token)?)),
            Expression::Symbol(token) => match text(token).as_str() {
                "true" => Ok(("true".into(), Ty::Bool)),
                "false" => Ok(("false".into(), Ty::Bool)),
                other => bail!("`{other}` is not supported on the GPU"),
            },
            Expression::Parentheses { expression, .. } => {
                let (c, ty) = self.expression(expression, scope)?;
                Ok((format!("({c})"), ty))
            }
            Expression::TypeAssertion { expression, .. } => self.expression(expression, scope),
            Expression::UnaryOperator { unop, expression } => {
                let (c, ty) = self.expression(expression, scope)?;
                match unop {
                    UnOp::Minus(_) if ty.numeric() => Ok((format!("(-{c})"), ty)),
                    UnOp::Minus(_) if ty == Ty::Vec => Ok((format!("v_neg({c})"), ty)),
                    UnOp::Not(_) if ty == Ty::Bool => Ok((format!("(!{c})"), ty)),
                    _ => bail!("not supported on the GPU: {}", first_line(expression)),
                }
            }
            Expression::BinaryOperator { lhs, binop, rhs } => {
                let power = match binop {
                    BinOp::Caret(_) => constant(rhs, &scope.module.constants),
                    _ => None,
                };
                let a = self.expression(lhs, scope)?;
                let b = self.expression(rhs, scope)?;
                let op = text(binop.token());
                match op.as_str() {
                    "and" | "or" => {
                        if a.1 != Ty::Bool || b.1 != Ty::Bool {
                            bail!("`{op}` needs true/false values on the GPU: {}", first_line(expression));
                        }
                        let c = if op == "and" { "&&" } else { "||" };
                        Ok((format!("({} {c} {})", a.0, b.0), Ty::Bool))
                    }
                    "==" | "~=" if a.1 == Ty::Vec || b.1 == Ty::Vec => {
                        a.1.join(b.1)?;
                        let not = if op == "~=" { "!" } else { "" };
                        Ok((format!("({not}v_eq({}, {}))", a.0, b.0), Ty::Bool))
                    }
                    "==" | "~=" | "<" | "<=" | ">" | ">=" => {
                        a.1.join(b.1)?;
                        if a.1 == Ty::Vec {
                            bail!("vectors cannot be compared with {op}: {}", first_line(expression));
                        }
                        let c = if op == "~=" { "!=" } else { op.as_str() };
                        Ok((format!("({} {c} {})", a.0, b.0), Ty::Bool))
                    }
                    _ => arithmetic(&op, a, b, power, self.fast),
                }
            }
            Expression::IfExpression(i) => {
                let mut arms = vec![];
                arms.push((self.condition(i.condition(), scope)?, self.expression(i.if_expression(), scope)?));
                for e in i.else_if_expressions().into_iter().flatten() {
                    arms.push((self.condition(e.condition(), scope)?, self.expression(e.expression(), scope)?));
                }
                let (mut c, mut ty) = self.expression(i.else_expression(), scope)?;
                for (_, arm) in &arms {
                    ty = ty.join(arm.1)?;
                }
                for (condition, arm) in arms.into_iter().rev() {
                    c = format!("({condition} ? ({})({}) : ({})({c}))", ty.c(), arm.0, ty.c());
                }
                Ok((c, ty))
            }
            Expression::Var(Var::Name(name)) => {
                let name = text(name);
                if let Some(local) = scope.find(&name) {
                    return Ok((local.c.clone(), local.ty));
                }
                if let Some(value) = scope.module.constants.get(&name) {
                    return Ok(literal(*value));
                }
                if let Some(found) = self.share(&Outside { root: name.clone(), fields: vec![] }, scope) {
                    return Ok(found);
                }
                bail!("`{name}` is not a number known when the kernel is built")
            }
            Expression::Var(Var::Expression(e)) => match library_value(&e.to_string()) {
                Some("HUGE") => Ok(("((real)INFINITY)".into(), Ty::Num)),
                Some(c) => Ok((format!("((real){c})"), Ty::Num)),
                None => {
                    if let Some((table, value)) = vector_constant(&e.to_string())
                        && vectors_builtin(&scope.module, table)
                    {
                        return Ok((vector_literal(value), Ty::Vec));
                    }
                    let no = || anyhow!("not supported on the GPU: {}", first_line(&**e));
                    let Some((value, index)) = path(e).filter(|(v, _)| {
                        scope.find(&v.root).is_some() || !vectors_builtin(&scope.module, &v.root)
                    }) else {
                        return self.chain(e.prefix(), e.suffixes().collect(), scope);
                    };
                    if index.is_none()
                        && let [field] = value.fields.as_slice()
                        && let Some(local) = scope.find(&value.root).filter(|l| l.ty == Ty::Vec).cloned()
                    {
                        return vector_field(&local.c, field);
                    }
                    let local = scope.find(&value.name()).map(|local| (local.c.clone(), local.ty));
                    let found = match local {
                        Some(found) => Some(found),
                        None if scope.find(&value.root).is_some() => None,
                        None => self.share(&value, scope),
                    };
                    let (c, kind) = found.ok_or_else(no)?;
                    let Some(index) = index else { return Ok((c, kind)) };
                    if kind != Ty::Table {
                        bail!("`{}` is not an array of numbers", value.name());
                    }
                    let (index, kind) = self.expression(index, scope)?;
                    if !kind.numeric() {
                        bail!("an index must be a number: {}", first_line(&**e));
                    }
                    let line = e.start_position().map(|p| p.line()).unwrap_or(0);
                    Ok((format!("((real)element({c}, {index}, {line}))"), Ty::Num))
                }
            },
            Expression::FunctionCall(call) if plain_call(call).is_none() => {
                self.chain(call.prefix(), call.suffixes().collect(), scope)
            }
            Expression::FunctionCall(call) => match self.multi(call, scope)? {
                Some((c, returns, _)) => match returns.as_slice() {
                    [] => bail!("{} gives no value", first_line(call)),
                    [ty] => Ok((c, *ty)),
                    [ty, ..] => Ok((format!("{c}.r0"), *ty)),
                },
                None => self.builtin(call, scope),
            },
            other => bail!("not supported on the GPU: {}", first_line(other)),
        }
    }

    /// A call of a Luau helper: C text, what it returns, the function's C name.
    fn multi(&mut self, call: &FunctionCall, scope: &mut Scope) -> Result<Option<(String, Vec<Ty>, String)>> {
        let (table, name, args) = plain_call(call).with_context(|| format!("unsupported call {}", first_line(call)))?;
        let Some((module, key)) = target(&scope.module, &(table, name), self.resolver)? else { return Ok(None) };
        let mut parts = vec![];
        for arg in args {
            parts.push(self.expression(arg, scope)?);
        }
        let kinds: Vec<Ty> = parts.iter().map(|p| p.1).collect();
        let function = self.function(&module, &key, &kinds)?;
        for (part, written) in parts.iter().zip(&function.writes) {
            if *written {
                scope.written.push(part.0.clone());
            }
        }
        let list: Vec<String> = std::iter::once("E".to_string()).chain(parts.into_iter().map(|p| p.0)).collect();
        Ok(Some((format!("{}({})", function.c_name, list.join(", ")), function.returns.clone(), function.c_name.clone())))
    }

    /// A value at the top level of the helper's module.
    fn share(&self, value: &Outside, scope: &Scope) -> Option<(String, Ty)> {
        let (c, ty) = self.shares.get(&Shared { module: scope.module.path.clone(), value: value.clone() })?;
        Some((format!("E.{c}"), *ty))
    }

    fn function(&mut self, module: &Rc<Module>, name: &str, kinds: &[Ty]) -> Result<Rc<Function>> {
        let key: Key = (module.path.clone(), name.to_string(), kinds.to_vec());
        if let Some(done) = self.done.get(&key) {
            return Ok(done.clone());
        }
        if self.active.contains(&key) {
            bail!("{name} calls itself, which the GPU cannot run");
        }
        let body = module.functions.get(name).with_context(|| format!("function {name} was not found"))?;
        self.active.push(key.clone());
        let mut scope = Scope::new(module.clone(), assigned_names(body.block()));
        let mut params = vec!["const Env &E".to_string()];
        let mut head = String::new();
        let mut buffers = vec![];
        for (i, parameter) in body.parameters().iter().enumerate() {
            let Parameter::Name(token) = parameter else { bail!("{name} takes `...`") };
            let parameter = text(token);
            let ty = *kinds.get(i).with_context(|| format!("{name} is called with too few values"))?;
            let c = scope.fresh(&parameter);
            params.push(format!("{} {c}", ty.c()));
            buffers.push(c.clone());
            if ty.numeric() && scope.reassigned.contains(&parameter) {
                writeln!(head, "\treal {c}_r = (real){c};")?;
                scope.declare(&parameter, Local { c: format!("{c}_r"), ty: Ty::Num, capture: false });
            } else {
                scope.declare(&parameter, Local { c, ty, capture: false });
            }
        }
        if kinds.len() >= params.len() {
            bail!("{name} is called with too many values");
        }
        let mut code = String::new();
        // Helpers may return anywhere; `continue` outside a loop cannot happen in valid Luau.
        self.block(body.block(), &mut scope, &mut code, 1, false).with_context(|| format!("in {name}"))?;
        let returns = scope.returns.clone().unwrap_or_default();
        self.next += 1;
        let c_name = format!("f{}_{}", self.next, name.replace('.', "_"));
        let result = match returns.as_slice() {
            [] => "void".to_string(),
            [ty] => ty.c().to_string(),
            many => {
                let fields: Vec<String> = many.iter().enumerate().map(|(i, ty)| format!("{} r{i};", ty.c())).collect();
                writeln!(self.functions, "struct {c_name}_r {{ {} }};", fields.join(" "))?;
                format!("{c_name}_r")
            }
        };
        write!(self.functions, "DEV {result} {c_name}({}) {{\n{head}{code}}}\n", params.join(", "))?;
        self.active.pop();
        let written = scope.written();
        let writes = buffers.iter().map(|c| written.contains(c)).collect();
        self.written.extend(written.into_iter().filter(|c| self.shares.values().any(|s| s.0 == *c)));
        let function = Rc::new(Function { c_name, returns, writes });
        self.done.insert(key, function.clone());
        Ok(function)
    }

    /// Fields and calls one after another: `(a - b).Magnitude`, `a:Cross(b).Unit`,
    /// `Vector3.new(x, y, z):Dot(n)`.
    fn chain(&mut self, prefix: &Prefix, suffixes: Vec<&Suffix>, scope: &mut Scope) -> Result<(String, Ty)> {
        let mut value: Option<(String, Ty)> = None;
        let mut table: Option<String> = None;
        match prefix {
            Prefix::Name(name) => {
                let name = text(name);
                match scope.find(&name) {
                    Some(local) => value = Some((local.c.clone(), local.ty)),
                    None if vectors_builtin(&scope.module, &name) => table = Some(name),
                    None => bail!("`{name}` is not supported here on the GPU"),
                }
            }
            Prefix::Expression(e) => value = Some(self.expression(e, scope)?),
            other => bail!("not supported on the GPU: {}", other.to_string().trim()),
        }
        let mut function: Option<String> = None;
        for suffix in suffixes {
            match suffix {
                Suffix::Index(Index::Dot { name, .. }) => {
                    let name = text(name);
                    match (&value, &table) {
                        (Some((c, Ty::Vec)), _) => value = Some(vector_field(c, &name)?),
                        (None, Some(t)) => match vector_constant(&format!("{t}.{name}")) {
                            Some((_, v)) => {
                                value = Some((vector_literal(v), Ty::Vec));
                                table = None;
                            }
                            None => function = Some(name),
                        },
                        _ => bail!("only vectors have fields on the GPU: .{name}"),
                    }
                }
                Suffix::Call(Call::AnonymousCall(args)) => {
                    let (Some(t), Some(f)) = (table.take(), function.take()) else {
                        bail!("not supported on the GPU: {}", suffix.to_string().trim());
                    };
                    let mut parts = vec![];
                    for arg in arguments(args).context("only calls with (...) are supported")? {
                        parts.push(self.expression(arg, scope)?);
                    }
                    value = Some(vector_function(&t, &f, &parts)?);
                }
                Suffix::Call(Call::MethodCall(m)) => {
                    let Some((c, Ty::Vec)) = value.take() else { bail!("only vectors have methods on the GPU") };
                    let mut parts = vec![(c, Ty::Vec)];
                    for arg in arguments(m.args()).context("only calls with (...) are supported")? {
                        parts.push(self.expression(arg, scope)?);
                    }
                    value = Some(vector_method(&text(m.name()), &parts)?);
                }
                other => bail!("not supported on the GPU: {}", other.to_string().trim()),
            }
        }
        value.context("a table is not a value on the GPU")
    }

    fn builtin(&mut self, call: &FunctionCall, scope: &mut Scope) -> Result<(String, Ty)> {
        let (table, name, args) = plain_call(call).context("unsupported call")?;
        let table = table.context("unsupported call")?;
        let mut parts = vec![];
        for arg in &args {
            parts.push(self.expression(arg, scope)?);
        }
        if vectors_builtin(&scope.module, &table) {
            return vector_function(&table, &name, &parts);
        }
        let widest = parts.iter().map(|p| p.1.bits()).try_fold(0, |a, b| Some(a.max(b?)));
        let all_int = widest.is_some();
        let line = call.start_position().map(|p| p.line()).unwrap_or(0);
        let unknown = || anyhow!("{table}.{name} is not supported on the GPU");
        if table == "buffer" {
            let kinds: [(&str, &str, usize, Ty); 8] = [
                ("i8", "signed char", 1, Ty::Int(8)),
                ("u8", "unsigned char", 1, Ty::Int(8)),
                ("i16", "short", 2, Ty::Int(16)),
                ("u16", "unsigned short", 2, Ty::Int(16)),
                ("i32", "int", 4, Ty::Int(32)),
                ("u32", "unsigned int", 4, Ty::Int(32)),
                ("f32", "float", 4, Ty::Num),
                ("f64", "double", 8, Ty::Num),
            ];
            if name == "len" {
                return Ok((format!("{}.n", parts[0].0), Ty::Int(32)));
            }
            let find = |kind: &str| kinds.iter().find(|k| k.0 == kind).copied();
            if let Some((_, c, _, ty)) = name.strip_prefix("read").and_then(find) {
                let [buf, at] = parts.as_slice() else { return Err(unknown()) };
                let value = format!("rd<{c}>({}, (i64)({}), {line})", buf.0, at.0);
                return Ok((format!("(({}){value})", ty.c()), ty));
            }
            if let Some((_, c, _, ty)) = name.strip_prefix("write").and_then(find) {
                let [buf, at, value] = parts.as_slice() else { return Err(unknown()) };
                scope.written.push(buf.0.clone());
                // Whole-number writes wrap the way Luau's do: through a 64-bit integer.
                let value = if ty.bits().is_some() { format!("({c})(i64)({})", value.0) } else { format!("({c})({})", value.0) };
                return Ok((format!("wr<{c}>({}, (i64)({}), {value}, {line})", buf.0, at.0), Ty::Bool));
            }
            return Err(unknown());
        }
        if parts.iter().any(|p| !p.1.numeric()) {
            bail!("{table}.{name} needs numbers");
        }
        let c = |i: usize| parts[i].0.clone();
        let real = |i: usize| format!("((real)({}))", parts[i].0);
        if table == "bit32" {
            let u = |i: usize| format!("((unsigned int)(i64)({}))", parts[i].0);
            let fold = |op: &str| (0..parts.len()).map(u).collect::<Vec<_>>().join(op);
            let c = match (name.as_str(), parts.len()) {
                ("band", 1..) => fold(" & "),
                ("bor", 1..) => fold(" | "),
                ("bxor", 1..) => fold(" ^ "),
                ("bnot", 1) => format!("~{}", u(0)),
                ("lshift", 2) => format!("l_shl({}, {})", u(0), c(1)),
                ("rshift", 2) => format!("l_shr({}, {})", u(0), c(1)),
                _ => return Err(unknown()),
            };
            return Ok((format!("((i64)({c}))"), Ty::Int(32)));
        }
        let wide = parts.iter().any(|p| p.1 == Ty::Wide);
        let ty = widest.map_or(if wide { Ty::Wide } else { Ty::Num }, Ty::Int);
        let one = |f: &str| Ok((format!("{f}({})", real(0)), Ty::Num));
        match (name.as_str(), parts.len()) {
            ("floor" | "ceil" | "round", 1) if all_int => Ok((c(0), ty)),
            // Fast mode takes rounded values to fit 32 bits, so that indexes stay exact.
            ("floor" | "ceil" | "round", 1) if self.fast => {
                let bits = if parts[0].1 == Ty::Wide { 53 } else { 32 };
                Ok((format!("((i64){name}({}))", c(0)), Ty::Int(bits)))
            }
            ("floor" | "ceil" | "round" | "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp", 1) => one(&name),
            ("log", 1) => one("log"),
            ("abs", 1) => Ok((format!("l_abs({})", c(0)), ty)),
            ("sign", 1) => Ok((format!("l_sign({})", c(0)), ty)),
            ("rad", 1) => Ok((format!("({} * (real)(3.14159265358979323846 / 180.0))", real(0)), Ty::Num)),
            ("atan2" | "pow" | "fmod", 2) => Ok((format!("{name}({}, {})", real(0), real(1)), Ty::Num)),
            ("min" | "max", 1..) => {
                let mut out = format!("(({})({}))", ty.c(), c(0));
                for i in 1..parts.len() {
                    out = format!("l_{name}<{}>({out}, {})", ty.c(), c(i));
                }
                Ok((out, ty))
            }
            ("clamp", 3) => Ok((format!("l_clamp<{}>({}, {}, {})", ty.c(), c(0), c(1), c(2)), ty)),
            ("lerp", 3) => Ok((format!("l_lerp({}, {}, {})", real(0), real(1), real(2)), Ty::Num)),
            _ => Err(unknown()),
        }
    }
}

const IN_LOOP: &str = "\0loop";

impl Scope {
    fn in_loop(&self) -> bool {
        self.find(IN_LOOP).is_some()
    }
}

fn literal(value: f64) -> (String, Ty) {
    if value.fract() == 0.0 && value.abs() < 9e15 && !(value == 0.0 && value.is_sign_negative()) {
        (format!("((i64){}LL)", value as i64), Ty::Int(bits_of(value)))
    } else {
        (format!("((real){value:?})"), Ty::Num)
    }
}

/// Bits a whole number needs.
pub fn bits_of(value: f64) -> u8 {
    (64 - (value.abs() as u64).leading_zeros()) as u8
}

fn arithmetic(op: &str, a: (String, Ty), b: (String, Ty), power: Option<f64>, fast: bool) -> Result<(String, Ty)> {
    if a.1 == Ty::Vec || b.1 == Ty::Vec {
        return vector_arithmetic(op, a, b);
    }
    if !a.1.numeric() || !b.1.numeric() {
        bail!("`{op}` needs numbers");
    }
    let wide = match (a.1, b.1) {
        (Ty::Int(x), Ty::Int(y)) => Some(match op {
            "+" | "-" => x.max(y) + 1,
            "*" => x + y,
            "%" => y,
            _ => x,
        }),
        _ => None,
    };
    let ty = match wide {
        Some(bits) if bits <= 53 => Ty::Int(bits),
        Some(_) if fast => Ty::Wide,
        _ if a.1 == Ty::Wide || b.1 == Ty::Wide => Ty::Wide,
        _ => Ty::Num,
    };
    let int = ty.bits().is_some();
    let real = if ty == Ty::Wide { Ty::Wide } else { Ty::Num };
    let (x, y) = (format!("({})({})", real.c(), a.0), format!("({})({})", real.c(), b.0));
    Ok(match op {
        "+" | "-" | "*" => (if int { format!("({} {op} {})", a.0, b.0) } else { format!("({x} {op} {y})") }, ty),
        "/" => (format!("({x} / {y})"), real),
        // A whole zero divisor must give inf or nan, so only constants stay whole.
        "//" if int && is_nonzero_literal(&b.0) => (format!("l_idiv({}, {})", a.0, b.0), ty),
        "//" if fast && real == Ty::Num => (format!("((i64)floor({x} / {y}))"), Ty::Int(32)),
        "//" => (format!("floor({x} / {y})"), real),
        "%" if int && is_nonzero_literal(&b.0) => (format!("l_imod({}, {})", a.0, b.0), ty),
        "%" => (format!("l_mod<{}>({x}, {y})", real.c()), real),
        // Luau's own shortcuts, so results agree with it.
        "^" if power == Some(2.0) => (format!("l_sq({x})"), Ty::Num),
        "^" if power == Some(3.0) => (format!("l_cube({x})"), Ty::Num),
        "^" if power == Some(0.5) => (format!("sqrt({x})"), Ty::Num),
        "^" => (format!("pow({x}, {y})"), Ty::Num),
        other => bail!("operator {other} is not supported on the GPU"),
    })
}

fn is_nonzero_literal(c: &str) -> bool {
    c.strip_prefix("((i64)").and_then(|r| r.strip_suffix("LL)")).and_then(|n| n.parse::<i64>().ok()).is_some_and(|n| n != 0)
}

/// As Luau's VM does it: vectors part by part, a number made a float first.
fn vector_arithmetic(op: &str, a: (String, Ty), b: (String, Ty)) -> Result<(String, Ty)> {
    let c = match (op, a.1, b.1) {
        ("+", Ty::Vec, Ty::Vec) => format!("v_add({}, {})", a.0, b.0),
        ("-", Ty::Vec, Ty::Vec) => format!("v_sub({}, {})", a.0, b.0),
        ("*", Ty::Vec, Ty::Vec) => format!("v_mul({}, {})", a.0, b.0),
        ("/", Ty::Vec, Ty::Vec) => format!("v_div({}, {})", a.0, b.0),
        ("*", Ty::Vec, _) => format!("v_scale({}, {})", a.0, float_of(&b)?),
        ("*", _, Ty::Vec) => format!("v_scale({}, {})", b.0, float_of(&a)?),
        ("/", Ty::Vec, _) => format!("v_divs({}, {})", a.0, float_of(&b)?),
        ("/", _, Ty::Vec) => format!("v_sdiv({}, {})", float_of(&a)?, b.0),
        ("//", Ty::Vec, Ty::Vec) => format!("v_floor(v_div({}, {}))", a.0, b.0),
        ("//", Ty::Vec, _) => format!("v_floor(v_divs({}, {}))", a.0, float_of(&b)?),
        ("//", _, Ty::Vec) => format!("v_floor(v_sdiv({}, {}))", float_of(&a)?, b.0),
        _ => bail!("`{op}` is not supported for vectors on the GPU"),
    };
    Ok((c, Ty::Vec))
}

/// `v.X`, `v.Magnitude`, `v.Unit`.
fn vector_field(c: &str, name: &str) -> Result<(String, Ty)> {
    Ok(match name {
        "X" | "x" => (format!("((real)({c}).x)"), Ty::Num),
        "Y" | "y" => (format!("((real)({c}).y)"), Ty::Num),
        "Z" | "z" => (format!("((real)({c}).z)"), Ty::Num),
        "Magnitude" => (format!("((real)v_len({c}))"), Ty::Num),
        "Unit" => (format!("v_unit({c})"), Ty::Vec),
        other => bail!("vectors have no field {other} on the GPU"),
    })
}

/// Methods of Roblox's Vector3 and Vector2 (the first part is the vector).
fn vector_method(name: &str, parts: &[(String, Ty)]) -> Result<(String, Ty)> {
    let vec = |i: usize| match parts.get(i) {
        Some((c, Ty::Vec)) => Ok(c.clone()),
        _ => Err(anyhow!(":{name} needs a vector as value {i}")),
    };
    let fold = |f: &str| -> Result<String> {
        let mut out = vec(0)?;
        for i in 1..parts.len() {
            out = format!("{f}({out}, {})", vec(i)?);
        }
        Ok(out)
    };
    Ok(match (name, parts.len()) {
        ("Dot", 2) => (format!("((real)v_dot({}, {}))", vec(0)?, vec(1)?), Ty::Num),
        ("Cross", 2) => (format!("v_cross({}, {})", vec(0)?, vec(1)?), Ty::Vec),
        ("Lerp", 3) => (format!("v_lerp({}, {}, {})", vec(0)?, vec(1)?, float_of(&parts[2])?), Ty::Vec),
        ("Min", 1..) => (fold("v_min")?, Ty::Vec),
        ("Max", 1..) => (fold("v_max")?, Ty::Vec),
        ("Abs", 1) => (format!("v_abs({})", vec(0)?), Ty::Vec),
        ("Floor", 1) => (format!("v_floor({})", vec(0)?), Ty::Vec),
        ("Ceil", 1) => (format!("v_ceil({})", vec(0)?), Ty::Vec),
        ("Sign", 1) => (format!("v_sign({})", vec(0)?), Ty::Vec),
        ("Angle", 2) => (format!("((real)v_angle({}, {}))", vec(0)?, vec(1)?), Ty::Num),
        ("FuzzyEq", 2) => (format!("v_fuzzy({}, {}, 1e-5f)", vec(0)?, vec(1)?), Ty::Bool),
        ("FuzzyEq", 3) => (format!("v_fuzzy({}, {}, {})", vec(0)?, vec(1)?, float_of(&parts[2])?), Ty::Bool),
        _ => bail!("vectors have no method :{name} with {} values on the GPU", parts.len() - 1),
    })
}

/// `Vector3.new`, `Vector2.new` and Luau's `vector` library.
fn vector_function(table: &str, name: &str, parts: &[(String, Ty)]) -> Result<(String, Ty)> {
    let vec = |i: usize| match parts.get(i) {
        Some((c, Ty::Vec)) => Ok(c.clone()),
        _ => Err(anyhow!("{table}.{name} needs a vector as value {}", i + 1)),
    };
    let part = |i: usize| parts.get(i).map_or(Ok("0.0f".to_string()), float_of);
    let fold = |f: &str| -> Result<String> {
        let mut out = vec(0)?;
        for i in 1..parts.len() {
            out = format!("{f}({out}, {})", vec(i)?);
        }
        Ok(out)
    };
    Ok(match (table, name, parts.len()) {
        ("Vector3", "new", 0..=3) => (format!("v3({}, {}, {})", part(0)?, part(1)?, part(2)?), Ty::Vec),
        ("Vector2", "new", 0..=2) => (format!("v3({}, {}, 0.0f)", part(0)?, part(1)?), Ty::Vec),
        ("vector", "create", 2..=3) => (format!("v3({}, {}, {})", part(0)?, part(1)?, part(2)?), Ty::Vec),
        ("vector", "magnitude", 1) => (format!("((real)v_len({}))", vec(0)?), Ty::Num),
        ("vector", "normalize", 1) => (format!("v_normalize({})", vec(0)?), Ty::Vec),
        ("vector", "dot", 2) => (format!("((real)v_dot({}, {}))", vec(0)?, vec(1)?), Ty::Num),
        ("vector", "cross", 2) => (format!("v_cross({}, {})", vec(0)?, vec(1)?), Ty::Vec),
        ("vector", "floor", 1) => (format!("v_floor({})", vec(0)?), Ty::Vec),
        ("vector", "ceil", 1) => (format!("v_ceil({})", vec(0)?), Ty::Vec),
        ("vector", "abs", 1) => (format!("v_abs({})", vec(0)?), Ty::Vec),
        ("vector", "sign", 1) => (format!("v_sign({})", vec(0)?), Ty::Vec),
        ("vector", "min", 1..) => (fold("v_lmin")?, Ty::Vec),
        ("vector", "max", 1..) => (fold("v_lmax")?, Ty::Vec),
        ("vector", "clamp", 3) => (format!("v_clamp({}, {}, {})", vec(0)?, vec(1)?, vec(2)?), Ty::Vec),
        ("vector", "lerp", 3) => (format!("v_llerp({}, {}, {})", vec(0)?, vec(1)?, float_of(&parts[2])?), Ty::Vec),
        _ => bail!("{table}.{name} with {} values is not supported on the GPU", parts.len()),
    })
}

const PRELUDE_HEAD: &str = "typedef long long i64;\ntypedef unsigned char u8;\n";

const UNCHECKED: &str = r#"
#define DEV __device__ __forceinline__
struct Buf { u8 *p; i64 n; i64 *error; };
DEV void reads(Buf b, i64 at, int size, int line) {}
DEV void writes(Buf b, i64 at, int size, int line) {}
"#;

/// Two iterations must not touch the same byte when one of them writes it. For every byte of a
/// buffer the kernel writes, `w` and `r` keep the first iteration that wrote and that read it:
/// `(iteration + 1) << 20 | line`, with the top bit set once other iterations read it too. Two
/// writers are found on the spot, a writer and a reader by `CHECK_READS` afterwards, so what is
/// found does not depend on how the iterations were timed. `error` + 1 takes the first pair:
/// kind (1: both write, 2: one reads), byte, the entries, `w`.
const CHECKS: &str = r#"
#define DEV __device__ __forceinline__
typedef unsigned long long u64;
struct Buf { u8 *p; i64 n; i64 *error; i64 *w; i64 *r; i64 me; };
DEV void reads(Buf b, i64 at, int size, int line) {
	if (!b.w) return;
	u64 mine = (u64)(b.me + 1) << 20 | line;
	for (int i = 0; i < size; i++) {
		u64 old = atomicCAS((u64 *)b.r + at + i, 0ULL, mine);
		if (old != 0 && (old & ~(1ULL << 63)) >> 20 != mine >> 20) atomicOr((u64 *)b.r + at + i, 1ULL << 63);
	}
}
DEV void writes(Buf b, i64 at, int size, int line) {
	if (!b.w) return;
	u64 mine = (u64)(b.me + 1) << 20 | line;
	for (int i = 0; i < size; i++) {
		u64 old = atomicCAS((u64 *)b.w + at + i, 0ULL, mine);
		if (old != 0 && old >> 20 != mine >> 20 && atomicCAS((u64 *)b.error + 1, 0ULL, 1ULL) == 0) {
			b.error[2] = at + i; b.error[3] = old; b.error[4] = mine; b.error[5] = (i64)b.w;
		}
	}
}
"#;

pub const CHECK_READS: &str = r#"
typedef unsigned long long u64;
extern "C" __global__ void kernel(long long count, long long *error, u64 *w, u64 *r) {
	long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (at >= count || w[at] == 0 || r[at] == 0) return;
	bool many = r[at] >> 63;
	u64 reader = r[at] & ~(1ULL << 63);
	if (reader >> 20 == w[at] >> 20 && !many) return;
	if (atomicCAS((u64 *)error + 1, 0ULL, 2ULL) == 0) {
		error[2] = at; error[3] = w[at]; error[4] = r[at]; error[5] = (long long)w;
	}
}
"#;

/// Puts the totals of neighbouring iterations together (see `Total`). op 0: sums. 1 to 4: the first
/// of the smallest, of the largest, the last of the smallest, of the largest, and its place. 5: sums,
/// and the sum of the sizes, which is not a number unless all of them are whole.
pub const REDUCE: &str = r#"
typedef long long i64;
extern "C" __global__ void kernel(i64 chunks, i64 chunk, i64 count, i64 op, const double *in, double *out) {
	i64 at = (i64)blockIdx.x * blockDim.x + threadIdx.x;
	if (at >= chunks) return;
	i64 end = (at + 1) * chunk < count ? (at + 1) * chunk : count;
	if (op == 0) {
		double sum = -0.0;
		for (i64 i = at * chunk; i < end; i++) sum += in[i];
		out[at] = sum;
		return;
	}
	if (op == 5) {
		double sum = -0.0, size = 0;
		for (i64 i = at * chunk; i < end; i++) {
			double e = in[i];
			sum += e;
			size += floor(e) == e ? fabs(e) : nan("");
		}
		out[at * 2] = sum;
		out[at * 2 + 1] = size;
		return;
	}
	double best = nan("");
	i64 place = at * chunk;
	for (i64 i = at * chunk; i < end; i++) {
		double e = in[i];
		bool better = op == 1 ? e < best : op == 2 ? e > best : op == 3 ? e <= best : e >= best;
		if (better || best != best) { best = e; place = i; }
	}
	out[at * 2] = best;
	out[at * 2 + 1] = (double)place;
}
"#;

const PRELUDE: &str = r#"
struct V3 { float x, y, z; };
DEV V3 v3(float x, float y, float z) { V3 v; v.x = x; v.y = y; v.z = z; return v; }
DEV V3 v_add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
DEV V3 v_sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
DEV V3 v_mul(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
DEV V3 v_div(V3 a, V3 b) { return v3(a.x / b.x, a.y / b.y, a.z / b.z); }
DEV V3 v_scale(V3 a, float n) { return v3(a.x * n, a.y * n, a.z * n); }
DEV V3 v_divs(V3 a, float n) { return v3(a.x / n, a.y / n, a.z / n); }
DEV V3 v_sdiv(float n, V3 a) { return v3(n / a.x, n / a.y, n / a.z); }
DEV V3 v_neg(V3 a) { return v3(-a.x, -a.y, -a.z); }
DEV bool v_eq(V3 a, V3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
DEV float v_dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
DEV float v_len(V3 a) { return sqrtf(v_dot(a, a)); }
DEV V3 v_unit(V3 a) { float l = v_len(a); return v3(a.x / l, a.y / l, a.z / l); }
DEV V3 v_normalize(V3 a) { float s = 1.0f / v_len(a); return v3(a.x * s, a.y * s, a.z * s); }
DEV V3 v_cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
DEV V3 v_lerp(V3 a, V3 b, float t) { return v3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t); }
// Luau's luai_lerpf, as this runtime's Luau is built (and as native code runs it): with an FMA.
DEV float f_llerp(float a, float b, float t) { return t == 1.0f ? b : fmaf(b - a, t, a); }
DEV V3 v_llerp(V3 a, V3 b, float t) { return v3(f_llerp(a.x, b.x, t), f_llerp(a.y, b.y, t), f_llerp(a.z, b.z, t)); }
DEV V3 v_min(V3 a, V3 b) { return v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
DEV V3 v_max(V3 a, V3 b) { return v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
DEV V3 v_lmin(V3 a, V3 b) { return v3(b.x < a.x ? b.x : a.x, b.y < a.y ? b.y : a.y, b.z < a.z ? b.z : a.z); }
DEV V3 v_lmax(V3 a, V3 b) { return v3(b.x > a.x ? b.x : a.x, b.y > a.y ? b.y : a.y, b.z > a.z ? b.z : a.z); }
DEV float f_clamp(float v, float lo, float hi) { float r = v < lo ? lo : v; return r > hi ? hi : r; }
DEV V3 v_clamp(V3 v, V3 lo, V3 hi) { return v3(f_clamp(v.x, lo.x, hi.x), f_clamp(v.y, lo.y, hi.y), f_clamp(v.z, lo.z, hi.z)); }
DEV V3 v_abs(V3 a) { return v3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
DEV V3 v_floor(V3 a) { return v3(floorf(a.x), floorf(a.y), floorf(a.z)); }
DEV V3 v_ceil(V3 a) { return v3(ceilf(a.x), ceilf(a.y), ceilf(a.z)); }
DEV float f_sign(float v) { return v > 0.0f ? 1.0f : v < 0.0f ? -1.0f : 0.0f; }
DEV V3 v_sign(V3 a) { return v3(f_sign(a.x), f_sign(a.y), f_sign(a.z)); }
DEV float v_angle(V3 a, V3 b) { V3 c = v_cross(a, b); return (float)atan2((double)sqrtf(v_dot(c, c)), (double)v_dot(a, b)); }
DEV bool v_fuzzy(V3 a, V3 b, float e) {
	return fabsf(a.x - b.x) <= e * (1.0f + fabsf(a.x)) && fabsf(a.y - b.y) <= e * (1.0f + fabsf(a.y)) && fabsf(a.z - b.z) <= e * (1.0f + fabsf(a.z));
}
struct Table { double *p; i64 n; i64 *error; };
// A place between two elements, like one past the end, is nil in Luau.
template <typename T> DEV double element(Table t, T at, int line) {
	i64 i = (i64)at;
	if (i < 1 || i > t.n || (T)i != at) { *t.error = line; return 0; }
	return t.p[i - 1];
}
template <typename T> DEV T rd(Buf b, i64 at, int line) {
	if (at < 0 || at + (i64)sizeof(T) > b.n) { *b.error = line; return (T)0; }
	reads(b, at, sizeof(T), line);
	u8 *p = b.p + at;
	if (((i64)p & (sizeof(T) - 1)) == 0) return *(T *)p;
	T out; u8 *o = (u8 *)&out;
	for (int i = 0; i < (int)sizeof(T); i++) o[i] = p[i];
	return out;
}
template <typename T> DEV bool wr(Buf b, i64 at, T value, int line) {
	if (at < 0 || at + (i64)sizeof(T) > b.n) { *b.error = line; return false; }
	writes(b, at, sizeof(T), line);
	u8 *p = b.p + at;
	if (((i64)p & (sizeof(T) - 1)) == 0) { *(T *)p = value; return true; }
	u8 *v = (u8 *)&value;
	for (int i = 0; i < (int)sizeof(T); i++) p[i] = v[i];
	return true;
}
template <typename T> DEV T l_min(T a, T b) { return b < a ? b : a; }
template <typename T> DEV T l_max(T a, T b) { return b > a ? b : a; }
template <typename T> DEV T l_clamp(T v, T lo, T hi) { T r = v < lo ? lo : v; return r > hi ? hi : r; }
template <typename T> DEV T l_abs(T v) { return v < 0 ? -v : v; }
template <typename T> DEV T l_sign(T v) { return v > 0 ? (T)1 : v < 0 ? (T)-1 : (T)0; }
DEV real l_lerp(real a, real b, real t) { return t == 1 ? b : a + (b - a) * t; }
template <typename T> DEV T l_mod(T a, T b) { return a - floor(a / b) * b; }
DEV real l_sq(real a) { return a * a; }
DEV real l_cube(real a) { return a * a * a; }
DEV i64 l_idiv(i64 a, i64 b) { i64 q = a / b; return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q; }
DEV i64 l_imod(i64 a, i64 b) { i64 r = a % b; return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r; }
DEV unsigned int l_shl(unsigned int v, i64 n) { return n < 0 ? (n > -32 ? v >> -n : 0) : (n < 32 ? v << n : 0); }
DEV unsigned int l_shr(unsigned int v, i64 n) { return l_shl(v, -n); }
"#;
