//! TachibanaScript (`tscript`): an ergonomic, composable scripting language & Jupyter-style
//! stateful notebook kernel for interpretability experiments, data shuttling, and cluster
//! orchestration, with bi-directional compilation to/from Lab Visual DAG `WorkflowGraph`s.
//!
//! Example:
//! ```tscript
//! let model = "tiny-dense"
//! let prompts = ["Hello.", "Explain residual streams."]
//! let results = []
//! for p in prompts {
//!     let tok = @tokenize(text: p, bos: true)
//!     results = push(results, {prompt: p, n_tokens: len(tok.ids)})
//! }
//! emit(results)
//! artifact("token_counts", results)
//! ```

use crate::auth::Role;
use crate::bus::Caller;
use crate::ops::{self, Ctx};
use crate::workflow::{GraphEdge, GraphNode, NodeKind, NodePos, WorkflowGraph, WORKFLOW_SCHEMA};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_STEPS: usize = 20_000;
const MAX_KERNELS: usize = 64;
const MAX_PARSE_DEPTH: usize = 64;
const MAX_EVAL_DEPTH: usize = 64;
const MAX_STR_CONCAT_BYTES: usize = 1_048_576;
const MAX_ARR_CONCAT_ITEMS: usize = 10_000;

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Syntax-checks TachibanaScript source without executing any operations.
pub fn validate_source(source: &str) -> Result<()> {
    let mut parser = Parser { toks: lex(source)?, pos: 0, depth: 0 };
    let _ = parser.parse_program()?;
    Ok(())
}

// ---- Lexer ---------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Number(f64, bool), // (value, is_int)
    Str(String),
    Let,
    If,
    Else,
    For,
    In,
    True,
    False,
    Null,
    At,       // @
    Pipe,     // |>
    Eq,       // =
    EqEq,     // ==
    Ne,       // !=
    Lt,       // <
    Le,       // <=
    Gt,       // >
    Ge,       // >=
    And,      // &&
    Or,       // ||
    Bang,     // !
    Plus,     // +
    Minus,    // -
    Star,     // *
    Slash,    // /
    Percent,  // %
    LParen,   // (
    RParen,   // )
    LBrace,   // {
    RBrace,   // }
    LBracket, // [
    RBracket, // ]
    Comma,    // ,
    Colon,    // :
    Dot,      // .
    Semi,     // ;
    Newline,
    Eof,
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == '\n' {
            out.push(Tok::Newline);
            i += 1;
            continue;
        }
        if c == '#' || (c == '/' && chars.get(i + 1) == Some(&'/')) {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let mut s = String::new();
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                    match chars[i] {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        '\\' => s.push('\\'),
                        '"' => s.push('"'),
                        '\'' => s.push('\''),
                        other => {
                            s.push('\\');
                            s.push(other);
                        }
                    }
                } else {
                    s.push(chars[i]);
                }
                i += 1;
            }
            if i >= chars.len() {
                return Err(ops::bad("unterminated string literal in script"));
            }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut has_dot = false;
            while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == '.' && !has_dot && chars.get(i + 1).map(|n| n.is_ascii_digit()).unwrap_or(false))) {
                if chars[i] == '.' {
                    has_dot = true;
                }
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            let val: f64 = text.parse().map_err(|_| ops::bad(format!("invalid number {text:?}")))?;
            out.push(Tok::Number(val, !has_dot));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') {
                // Allow `-` inside identifiers only when not followed by space/digit? Keep `-` strictly as minus!
                if chars[i] == '-' {
                    break;
                }
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let tok = match ident.as_str() {
                "let" => Tok::Let,
                "if" => Tok::If,
                "else" => Tok::Else,
                "for" => Tok::For,
                "in" => Tok::In,
                "true" => Tok::True,
                "false" => Tok::False,
                "null" => Tok::Null,
                _ => Tok::Ident(ident),
            };
            out.push(tok);
            continue;
        }
        let next = chars.get(i + 1).copied();
        match (c, next) {
            ('|', Some('>')) => { out.push(Tok::Pipe); i += 2; }
            ('=', Some('=')) => { out.push(Tok::EqEq); i += 2; }
            ('!', Some('=')) => { out.push(Tok::Ne); i += 2; }
            ('<', Some('=')) => { out.push(Tok::Le); i += 2; }
            ('>', Some('=')) => { out.push(Tok::Ge); i += 2; }
            ('&', Some('&')) => { out.push(Tok::And); i += 2; }
            ('|', Some('|')) => { out.push(Tok::Or); i += 2; }
            ('@', _) => { out.push(Tok::At); i += 1; }
            ('=', _) => { out.push(Tok::Eq); i += 1; }
            ('<', _) => { out.push(Tok::Lt); i += 1; }
            ('>', _) => { out.push(Tok::Gt); i += 1; }
            ('!', _) => { out.push(Tok::Bang); i += 1; }
            ('+', _) => { out.push(Tok::Plus); i += 1; }
            ('-', _) => { out.push(Tok::Minus); i += 1; }
            ('*', _) => { out.push(Tok::Star); i += 1; }
            ('/', _) => { out.push(Tok::Slash); i += 1; }
            ('%', _) => { out.push(Tok::Percent); i += 1; }
            ('(', _) => { out.push(Tok::LParen); i += 1; }
            (')', _) => { out.push(Tok::RParen); i += 1; }
            ('{', _) => { out.push(Tok::LBrace); i += 1; }
            ('}', _) => { out.push(Tok::RBrace); i += 1; }
            ('[', _) => { out.push(Tok::LBracket); i += 1; }
            (']', _) => { out.push(Tok::RBracket); i += 1; }
            (',', _) => { out.push(Tok::Comma); i += 1; }
            (':', _) => { out.push(Tok::Colon); i += 1; }
            ('.', _) => { out.push(Tok::Dot); i += 1; }
            (';', _) => { out.push(Tok::Semi); i += 1; }
            _ => return Err(ops::bad(format!("unexpected character {c:?} in script"))),
        }
    }
    out.push(Tok::Eof);
    Ok(out)
}

// ---- AST & Parser --------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    For(String, Expr, Vec<Stmt>),
    Expr(Expr),
}

#[derive(Debug, Clone)]
enum Expr {
    Literal(Value),
    StrTemplate(String),
    Var(String),
    Array(Vec<Expr>),
    Object(Vec<(String, Expr)>),
    OpCall { op: String, node: Option<String>, args: Vec<(String, Expr)> },
    FnCall { name: String, args: Vec<Expr> },
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Pipe(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn with_depth<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(ops::bad(format!(
                "script exceeded maximum syntax nesting depth ({MAX_PARSE_DEPTH})"
            )));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }
    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn skip_sep(&mut self) {
        while matches!(self.peek(), Tok::Newline | Tok::Semi) {
            self.bump();
        }
    }
    fn expect(&mut self, want: Tok) -> Result<()> {
        if self.peek() == &want {
            self.bump();
            Ok(())
        } else {
            Err(ops::bad(format!("expected {want:?}, found {:?}", self.peek())))
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>> {
        let mut stmts = Vec::new();
        self.skip_sep();
        while self.peek() != &Tok::Eof {
            stmts.push(self.parse_stmt()?);
            self.skip_sep();
        }
        Ok(stmts)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.with_depth(|p| {
            p.skip_sep();
            p.expect(Tok::LBrace)?;
            let mut stmts = Vec::new();
            p.skip_sep();
            while p.peek() != &Tok::RBrace && p.peek() != &Tok::Eof {
                stmts.push(p.parse_stmt()?);
                p.skip_sep();
            }
            p.expect(Tok::RBrace)?;
            Ok(stmts)
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        self.with_depth(|p| match p.peek().clone() {
            Tok::Let => {
                p.bump();
                let Tok::Ident(name) = p.bump() else {
                    return Err(ops::bad("expected variable name after `let`"));
                };
                p.expect(Tok::Eq)?;
                let expr = p.parse_expr()?;
                Ok(Stmt::Let(name, expr))
            }
            Tok::If => {
                p.bump();
                let cond = p.parse_expr()?;
                let then_b = p.parse_block()?;
                let else_b = if p.peek() == &Tok::Else {
                    p.bump();
                    p.parse_block()?
                } else {
                    Vec::new()
                };
                Ok(Stmt::If(cond, then_b, else_b))
            }
            Tok::For => {
                p.bump();
                let Tok::Ident(var) = p.bump() else {
                    return Err(ops::bad("expected loop variable name after `for`"));
                };
                p.expect(Tok::In)?;
                let iter = p.parse_expr()?;
                let body = p.parse_block()?;
                Ok(Stmt::For(var, iter, body))
            }
            Tok::Ident(name) if p.toks.get(p.pos + 1) == Some(&Tok::Eq) => {
                p.bump();
                p.bump();
                let expr = p.parse_expr()?;
                Ok(Stmt::Assign(name, expr))
            }
            _ => Ok(Stmt::Expr(p.parse_expr()?)),
        })
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_pipe()
    }

    fn parse_pipe(&mut self) -> Result<Expr> {
        let mut left = self.parse_or()?;
        while self.peek() == &Tok::Pipe {
            self.bump();
            let right = self.parse_or()?;
            left = Expr::Pipe(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut left = self.parse_and()?;
        while self.peek() == &Tok::Or {
            self.bump();
            left = Expr::Binary("||".into(), Box::new(left), Box::new(self.parse_and()?));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut left = self.parse_cmp()?;
        while self.peek() == &Tok::And {
            self.bump();
            left = Expr::Binary("&&".into(), Box::new(left), Box::new(self.parse_cmp()?));
        }
        Ok(left)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut left = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => "==",
                Tok::Ne => "!=",
                Tok::Lt => "<",
                Tok::Le => "<=",
                Tok::Gt => ">",
                Tok::Ge => ">=",
                _ => break,
            };
            self.bump();
            left = Expr::Binary(op.into(), Box::new(left), Box::new(self.parse_add()?));
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut left = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => "+",
                Tok::Minus => "-",
                _ => break,
            };
            self.bump();
            left = Expr::Binary(op.into(), Box::new(left), Box::new(self.parse_mul()?));
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => "*",
                Tok::Slash => "/",
                Tok::Percent => "%",
                _ => break,
            };
            self.bump();
            left = Expr::Binary(op.into(), Box::new(left), Box::new(self.parse_unary()?));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Tok::Bang => {
                self.bump();
                self.with_depth(|p| Ok(Expr::Unary("!".into(), Box::new(p.parse_unary()?))))
            }
            Tok::Minus => {
                self.bump();
                self.with_depth(|p| Ok(Expr::Unary("-".into(), Box::new(p.parse_unary()?))))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.bump();
                    let Tok::Ident(field) = self.bump() else {
                        return Err(ops::bad("expected field name after `.`"));
                    };
                    expr = Expr::Field(Box::new(expr), field);
                }
                Tok::LBracket => {
                    self.bump();
                    let idx = self.with_depth(|p| p.parse_expr())?;
                    self.expect(Tok::RBracket)?;
                    expr = Expr::Index(Box::new(expr), Box::new(idx));
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        self.with_depth(|p| match p.bump() {
            Tok::Null => Ok(Expr::Literal(Value::Null)),
            Tok::True => Ok(Expr::Literal(Value::Bool(true))),
            Tok::False => Ok(Expr::Literal(Value::Bool(false))),
            Tok::Number(n, is_int) => {
                if is_int {
                    Ok(Expr::Literal(json!(n as i64)))
                } else {
                    Ok(Expr::Literal(json!(n)))
                }
            }
            Tok::Str(s) => {
                if s.contains("${") {
                    Ok(Expr::StrTemplate(s))
                } else {
                    Ok(Expr::Literal(Value::String(s)))
                }
            }
            Tok::LParen => {
                let e = p.parse_expr()?;
                p.expect(Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                p.skip_sep();
                while p.peek() != &Tok::RBracket && p.peek() != &Tok::Eof {
                    items.push(p.parse_expr()?);
                    p.skip_sep();
                    if p.peek() == &Tok::Comma {
                        p.bump();
                        p.skip_sep();
                    } else {
                        break;
                    }
                }
                p.expect(Tok::RBracket)?;
                Ok(Expr::Array(items))
            }
            Tok::LBrace => {
                let mut pairs = Vec::new();
                p.skip_sep();
                while p.peek() != &Tok::RBrace && p.peek() != &Tok::Eof {
                    let key = match p.bump() {
                        Tok::Ident(k) | Tok::Str(k) => k,
                        other => return Err(ops::bad(format!("expected object key, found {other:?}"))),
                    };
                    p.expect(Tok::Colon)?;
                    let val = p.parse_expr()?;
                    pairs.push((key, val));
                    p.skip_sep();
                    if p.peek() == &Tok::Comma {
                        p.bump();
                        p.skip_sep();
                    } else {
                        break;
                    }
                }
                p.expect(Tok::RBrace)?;
                Ok(Expr::Object(pairs))
            }
            Tok::At => {
                let Tok::Ident(op) = p.bump() else {
                    return Err(ops::bad("expected operation name after `@`"));
                };
                // Optional `@node-name` cluster target (allows `-` in peer name via Ident + Minus + Ident)
                let node = if p.peek() == &Tok::At {
                    p.bump();
                    let mut name = String::new();
                    loop {
                        match p.peek().clone() {
                            Tok::Ident(s) => { p.bump(); name.push_str(&s); }
                            Tok::Minus => { p.bump(); name.push('-'); }
                            Tok::Number(n, true) => { p.bump(); name.push_str(&(n as i64).to_string()); }
                            _ => break,
                        }
                    }
                    if name.is_empty() {
                        return Err(ops::bad("expected cluster node name after second `@`"));
                    }
                    Some(name)
                } else {
                    None
                };
                p.expect(Tok::LParen)?;
                let mut args = Vec::new();
                p.skip_sep();
                while p.peek() != &Tok::RParen && p.peek() != &Tok::Eof {
                    let key = match p.bump() {
                        Tok::Ident(k) | Tok::Str(k) => k,
                        other => return Err(ops::bad(format!("expected named argument key in @{op}(...), found {other:?}"))),
                    };
                    p.expect(Tok::Colon)?;
                    let val = p.parse_expr()?;
                    args.push((key, val));
                    p.skip_sep();
                    if p.peek() == &Tok::Comma {
                        p.bump();
                        p.skip_sep();
                    } else {
                        break;
                    }
                }
                p.expect(Tok::RParen)?;
                Ok(Expr::OpCall { op, node, args })
            }
            Tok::Ident(name) => {
                if p.peek() == &Tok::LParen {
                    p.bump();
                    let mut args = Vec::new();
                    p.skip_sep();
                    while p.peek() != &Tok::RParen && p.peek() != &Tok::Eof {
                        args.push(p.parse_expr()?);
                        p.skip_sep();
                        if p.peek() == &Tok::Comma {
                            p.bump();
                            p.skip_sep();
                        } else {
                            break;
                        }
                    }
                    p.expect(Tok::RParen)?;
                    Ok(Expr::FnCall { name, args })
                } else {
                    Ok(Expr::Var(name))
                }
            }
            other => Err(ops::bad(format!("unexpected token {other:?} in expression"))),
        })
    }
}

// ---- Evaluator -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptEvalResult {
    pub kernel_id: String,
    pub duration_ms: u64,
    pub value: Value,
    pub outputs: Vec<Value>,
    pub artifacts: Vec<String>,
    pub variables: HashMap<String, Value>,
}

fn scan_template_expr_end(after: &str) -> Option<usize> {
    let mut depth = 1usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in after.char_indices() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

struct EvalCtx<'a> {
    ctx: &'a Arc<Ctx>,
    caller: &'a Caller,
    env: HashMap<String, Value>,
    outputs: Vec<Value>,
    artifacts: Vec<String>,
    steps: usize,
    depth: usize,
}

impl<'a> EvalCtx<'a> {
    fn tick(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(anyhow!("script exceeded maximum execution budget ({MAX_STEPS} steps)"));
        }
        Ok(())
    }

    fn with_depth<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth >= MAX_EVAL_DEPTH {
            return Err(ops::bad(format!(
                "script evaluation exceeded maximum depth ({MAX_EVAL_DEPTH})"
            )));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn exec_block(&mut self, stmts: &[Stmt]) -> Result<Value> {
        self.with_depth(|ev| {
            let mut last = Value::Null;
            for s in stmts {
                ev.tick()?;
                match s {
                    Stmt::Let(name, expr) | Stmt::Assign(name, expr) => {
                        let v = ev.eval(expr)?;
                        ev.env.insert(name.clone(), v.clone());
                        last = v;
                    }
                    Stmt::If(cond, then_b, else_b) => {
                        if is_truthy(&ev.eval(cond)?) {
                            last = ev.exec_block(then_b)?;
                        } else if !else_b.is_empty() {
                            last = ev.exec_block(else_b)?;
                        }
                    }
                    Stmt::For(var, iter_expr, body) => {
                        let seq = ev.eval(iter_expr)?;
                        let items = seq
                            .as_array()
                            .cloned()
                            .ok_or_else(|| ops::bad("`for ... in` requires an array"))?;
                        for item in items {
                            ev.tick()?;
                            ev.env.insert(var.clone(), item);
                            last = ev.exec_block(body)?;
                        }
                    }
                    Stmt::Expr(expr) => {
                        last = ev.eval(expr)?;
                    }
                }
            }
            Ok(last)
        })
    }

    fn eval(&mut self, expr: &Expr) -> Result<Value> {
        self.tick()?;
        self.with_depth(|ev| ev.eval_inner(expr))
    }

    fn eval_inner(&mut self, expr: &Expr) -> Result<Value> {
        match expr {
            Expr::Literal(v) => Ok(v.clone()),
            Expr::StrTemplate(raw) => {
                let mut out = String::new();
                let mut rest = raw.as_str();
                while let Some(start) = rest.find("${") {
                    out.push_str(&rest[..start]);
                    let after = &rest[start + 2..];
                    let Some(end) = scan_template_expr_end(after) else {
                        return Err(ops::bad("unclosed `${...}` in string template"));
                    };
                    let inner = &after[..end];
                    let mut p = Parser { toks: lex(inner)?, pos: 0, depth: 0 };
                    let sub_expr = p.parse_expr()?;
                    p.skip_sep();
                    if p.peek() != &Tok::Eof {
                        return Err(ops::bad(format!(
                            "unexpected trailing token {:?} in `${{...}}` interpolation",
                            p.peek()
                        )));
                    }
                    let v = self.eval(&sub_expr)?;
                    let seg = match &v {
                        Value::String(s) => s.as_str(),
                        _ => "",
                    };
                    if v.is_string() {
                        if out.len().saturating_add(seg.len()) > MAX_STR_CONCAT_BYTES {
                            return Err(ops::bad("string template exceeded 1 MiB limit"));
                        }
                        out.push_str(seg);
                    } else {
                        let rep = v.to_string();
                        if out.len().saturating_add(rep.len()) > MAX_STR_CONCAT_BYTES {
                            return Err(ops::bad("string template exceeded 1 MiB limit"));
                        }
                        out.push_str(&rep);
                    }
                    rest = &after[end + 1..];
                }
                if out.len().saturating_add(rest.len()) > MAX_STR_CONCAT_BYTES {
                    return Err(ops::bad("string template exceeded 1 MiB limit"));
                }
                out.push_str(rest);
                Ok(Value::String(out))
            }
            Expr::Var(name) => self
                .env
                .get(name)
                .cloned()
                .ok_or_else(|| ops::bad(format!("undefined variable `{name}`"))),
            Expr::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it)?);
                }
                Ok(Value::Array(out))
            }
            Expr::Object(pairs) => {
                let mut map = Map::new();
                for (k, v) in pairs {
                    map.insert(k.clone(), self.eval(v)?);
                }
                Ok(Value::Object(map))
            }
            Expr::Field(base, field) => {
                let b = self.eval(base)?;
                Ok(b.get(field).cloned().unwrap_or(Value::Null))
            }
            Expr::Index(base, idx) => {
                let b = self.eval(base)?;
                let k = self.eval(idx)?;
                match (&b, &k) {
                    (Value::Array(arr), Value::Number(n)) => {
                        let i = n.as_i64().unwrap_or(-1);
                        let pos = if i < 0 { arr.len().wrapping_add(i as usize) } else { i as usize };
                        Ok(arr.get(pos).cloned().unwrap_or(Value::Null))
                    }
                    (Value::Object(obj), Value::String(s)) => Ok(obj.get(s).cloned().unwrap_or(Value::Null)),
                    _ => Ok(Value::Null),
                }
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner)?;
                match op.as_str() {
                    "!" => Ok(Value::Bool(!is_truthy(&v))),
                    "-" => checked_num_val(-v.as_f64().unwrap_or(0.0)),
                    _ => Err(ops::bad(format!("unknown unary op {op}"))),
                }
            }
            Expr::Binary(op, l, r) => {
                if op == "&&" {
                    let lv = self.eval(l)?;
                    return if !is_truthy(&lv) { Ok(Value::Bool(false)) } else { Ok(Value::Bool(is_truthy(&self.eval(r)?))) };
                }
                if op == "||" {
                    let lv = self.eval(l)?;
                    return if is_truthy(&lv) { Ok(Value::Bool(true)) } else { Ok(Value::Bool(is_truthy(&self.eval(r)?))) };
                }
                let lv = self.eval(l)?;
                let rv = self.eval(r)?;
                match op.as_str() {
                    "+" => match (&lv, &rv) {
                        (Value::String(a), Value::String(b)) => {
                            if a.len().saturating_add(b.len()) > MAX_STR_CONCAT_BYTES {
                                return Err(ops::bad("string concatenation exceeded 1 MiB limit"));
                            }
                            Ok(Value::String(format!("{a}{b}")))
                        }
                        (Value::String(a), b) => {
                            let bs = b.to_string();
                            if a.len().saturating_add(bs.len()) > MAX_STR_CONCAT_BYTES {
                                return Err(ops::bad("string concatenation exceeded 1 MiB limit"));
                            }
                            Ok(Value::String(format!("{a}{bs}")))
                        }
                        (a, Value::String(b)) => {
                            let as_ = a.to_string();
                            if as_.len().saturating_add(b.len()) > MAX_STR_CONCAT_BYTES {
                                return Err(ops::bad("string concatenation exceeded 1 MiB limit"));
                            }
                            Ok(Value::String(format!("{as_}{b}")))
                        }
                        (Value::Array(a), Value::Array(b)) => {
                            if a.len().saturating_add(b.len()) > MAX_ARR_CONCAT_ITEMS {
                                return Err(ops::bad("array concatenation exceeded 10000 item limit"));
                            }
                            let mut c = a.clone();
                            c.extend(b.clone());
                            Ok(Value::Array(c))
                        }
                        _ => checked_num_val(lv.as_f64().unwrap_or(0.0) + rv.as_f64().unwrap_or(0.0)),
                    },
                    "-" => checked_num_val(lv.as_f64().unwrap_or(0.0) - rv.as_f64().unwrap_or(0.0)),
                    "*" => checked_num_val(lv.as_f64().unwrap_or(0.0) * rv.as_f64().unwrap_or(0.0)),
                    "/" => {
                        let d = rv.as_f64().unwrap_or(0.0);
                        checked_num_val(if d.abs() > f64::EPSILON { lv.as_f64().unwrap_or(0.0) / d } else { 0.0 })
                    }
                    "%" => {
                        let d = rv.as_f64().unwrap_or(1.0);
                        checked_num_val(if d.abs() > f64::EPSILON { lv.as_f64().unwrap_or(0.0) % d } else { 0.0 })
                    }
                    "==" => Ok(Value::Bool(lv == rv)),
                    "!=" => Ok(Value::Bool(lv != rv)),
                    "<" => Ok(Value::Bool(lv.as_f64().unwrap_or(0.0) < rv.as_f64().unwrap_or(0.0))),
                    "<=" => Ok(Value::Bool(lv.as_f64().unwrap_or(0.0) <= rv.as_f64().unwrap_or(0.0))),
                    ">" => Ok(Value::Bool(lv.as_f64().unwrap_or(0.0) > rv.as_f64().unwrap_or(0.0))),
                    ">=" => Ok(Value::Bool(lv.as_f64().unwrap_or(0.0) >= rv.as_f64().unwrap_or(0.0))),
                    _ => Err(ops::bad(format!("unknown operator {op}"))),
                }
            }
            Expr::Pipe(lhs, rhs) => {
                let lv = self.eval(lhs)?;
                let prev = self.env.insert("_".into(), lv.clone());
                let res = match rhs.as_ref() {
                    Expr::FnCall { name, args } if args.is_empty() => {
                        self.call_builtin(name, vec![lv])
                    }
                    _ => self.eval(rhs),
                };
                match prev {
                    Some(v) => { self.env.insert("_".into(), v); }
                    None => { self.env.remove("_"); }
                }
                res
            }
            Expr::OpCall { op, node, args } => {
                let mut obj = Map::new();
                for (k, v) in args {
                    obj.insert(k.clone(), self.eval(v)?);
                }
                let target = node.as_deref().unwrap_or("local");
                let (_, res) = self.ctx.cluster.dispatch(self.ctx, self.caller, target, op, Value::Object(obj), 120)?;
                // Auto-unwrap finished job results when called inside a script
                if res.get("schema").and_then(|s| s.as_str()) == Some("lain-eval/job-status/v1") {
                    if let Some(inner) = res.get("result").filter(|r| !r.is_null()) {
                        return Ok(inner.clone());
                    }
                }
                Ok(res)
            }
            Expr::FnCall { name, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval(a)?);
                }
                self.call_builtin(name, vals)
            }
        }
    }

    fn call_builtin(&mut self, name: &str, args: Vec<Value>) -> Result<Value> {
        match name {
            "len" => {
                let v = args.first().unwrap_or(&Value::Null);
                let n = match v {
                    Value::Array(a) => a.len(),
                    Value::Object(o) => o.len(),
                    Value::String(s) => s.chars().count(),
                    _ => 0,
                };
                Ok(json!(n))
            }
            "keys" => match args.first() {
                Some(Value::Object(o)) => Ok(Value::Array(o.keys().cloned().map(Value::String).collect())),
                _ => Ok(json!([])),
            },
            "values" => match args.first() {
                Some(Value::Object(o)) => Ok(Value::Array(o.values().cloned().collect())),
                _ => Ok(json!([])),
            },
            "str" => Ok(Value::String(match args.first() {
                Some(Value::String(s)) => s.clone(),
                Some(v) => v.to_string(),
                None => String::new(),
            })),
            "num" => match args.first() {
                Some(Value::Number(n)) => Ok(Value::Number(n.clone())),
                Some(Value::String(s)) => match s.trim().parse::<f64>() {
                    Ok(v) => checked_num_val(v),
                    Err(_) => Ok(json!(0)),
                },
                _ => Ok(json!(0)),
            },
            "json" => Ok(Value::String(serde_json::to_string_pretty(args.first().unwrap_or(&Value::Null)).unwrap_or_default())),
            "range" => {
                let (start, end) = match args.len() {
                    1 => (0i128, args[0].as_i64().unwrap_or(0) as i128),
                    _ => (
                        args.first().and_then(|v| v.as_i64()).unwrap_or(0) as i128,
                        args.get(1).and_then(|v| v.as_i64()).unwrap_or(0) as i128,
                    ),
                };
                let capped = (end - start).clamp(0, 1000);
                Ok(Value::Array((0..capped).map(|i| json!((start + i) as i64)).collect()))
            }
            "push" => {
                let mut arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                if let Some(item) = args.get(1) {
                    if arr.len() >= MAX_ARR_CONCAT_ITEMS {
                        return Err(ops::bad("array exceeded 10000 item limit"));
                    }
                    arr.push(item.clone());
                }
                Ok(Value::Array(arr))
            }
            "min" => checked_num_val(args.first().and_then(|v| v.as_f64()).unwrap_or(0.0).min(args.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0))),
            "max" => checked_num_val(args.first().and_then(|v| v.as_f64()).unwrap_or(0.0).max(args.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0))),
            "abs" => checked_num_val(args.first().and_then(|v| v.as_f64()).unwrap_or(0.0).abs()),
            "round" => {
                let x = args.first().and_then(|v| v.as_f64()).unwrap_or(0.0);
                if !x.is_finite() {
                    return Err(ops::bad("round() requires a finite number"));
                }
                let places = args.get(1).and_then(|v| v.as_u64()).unwrap_or(0).min(15) as i32;
                let f = 10f64.powi(places);
                let rounded = (x * f).round() / f;
                if !rounded.is_finite() {
                    return Err(ops::bad("round() produced a non-finite float"));
                }
                checked_num_val(rounded)
            }
            "floor" => checked_num_val(args.first().and_then(|v| v.as_f64()).unwrap_or(0.0).floor()),
            "ceil" => checked_num_val(args.first().and_then(|v| v.as_f64()).unwrap_or(0.0).ceil()),
            "sum" => {
                let arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let s: f64 = arr.iter().filter_map(|v| v.as_f64()).sum();
                checked_num_val(s)
            }
            "mean" => {
                let arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let nums: Vec<f64> = arr.iter().filter_map(|v| v.as_f64()).collect();
                if nums.is_empty() {
                    Ok(json!(0.0))
                } else {
                    checked_num_val(nums.iter().sum::<f64>() / nums.len() as f64)
                }
            }
            "slice" => {
                let arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let start = args.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let end = args.get(2).and_then(|v| v.as_u64()).map(|e| e as usize).unwrap_or(arr.len());
                let s = start.min(arr.len());
                let e = end.min(arr.len()).max(s);
                Ok(Value::Array(arr[s..e].to_vec()))
            }
            "pluck" => {
                let arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let field = args.get(1).and_then(|v| v.as_str()).unwrap_or("");
                Ok(Value::Array(
                    arr.iter()
                        .map(|item| crate::workflow::extract_path(item, field).unwrap_or(Value::Null))
                        .collect(),
                ))
            }
            "sort_by" => {
                let mut arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let field = args.get(1).and_then(|v| v.as_str()).unwrap_or("");
                let desc = args.get(2).and_then(|v| v.as_bool()).unwrap_or(true);
                arr.sort_by(|a, b| {
                    let va = crate::workflow::extract_path(a, field).and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                    let vb = crate::workflow::extract_path(b, field).and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                    if desc { vb.total_cmp(&va) } else { va.total_cmp(&vb) }
                });
                Ok(Value::Array(arr))
            }
            "get" => {
                let target = args.first().unwrap_or(&Value::Null);
                let path = args.get(1).and_then(|v| v.as_str()).unwrap_or("");
                Ok(crate::workflow::extract_path(target, path)
                    .unwrap_or_else(|| args.get(2).cloned().unwrap_or(Value::Null)))
            }
            "merge" => {
                let mut out = Map::new();
                for a in args {
                    if let Value::Object(m) = a {
                        for (k, v) in m {
                            out.insert(k, v);
                        }
                    }
                }
                Ok(Value::Object(out))
            }
            "contains" => {
                let hay = args.first().unwrap_or(&Value::Null);
                let needle = args.get(1).unwrap_or(&Value::Null);
                let ok = match (hay, needle) {
                    (Value::String(s), Value::String(n)) => s.contains(n.as_str()),
                    (Value::Array(a), n) => a.contains(n),
                    (Value::Object(o), Value::String(k)) => o.contains_key(k),
                    _ => false,
                };
                Ok(Value::Bool(ok))
            }
            "replace" => {
                let s = args.first().and_then(|v| v.as_str()).unwrap_or("");
                let from = args.get(1).and_then(|v| v.as_str()).unwrap_or("");
                let to = args.get(2).and_then(|v| v.as_str()).unwrap_or("");
                Ok(Value::String(s.replace(from, to)))
            }
            "lower" => Ok(Value::String(args.first().and_then(|v| v.as_str()).unwrap_or("").to_lowercase())),
            "upper" => Ok(Value::String(args.first().and_then(|v| v.as_str()).unwrap_or("").to_uppercase())),
            "typeof" => {
                let t = match args.first().unwrap_or(&Value::Null) {
                    Value::Null => "null",
                    Value::Bool(_) => "boolean",
                    Value::Number(_) => "number",
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Object(_) => "object",
                };
                Ok(Value::String(t.into()))
            }
            "is_null" => Ok(Value::Bool(args.first().map(|v| v.is_null()).unwrap_or(true))),
            "join" => {
                let arr = args.first().and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let sep = args.get(1).and_then(|v| v.as_str()).unwrap_or(", ");
                let parts: Vec<String> = arr.iter().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).collect();
                Ok(Value::String(parts.join(sep)))
            }
            "split" => {
                let s = args.first().and_then(|v| v.as_str()).unwrap_or("");
                let sep = args.get(1).and_then(|v| v.as_str()).unwrap_or(" ");
                Ok(Value::Array(s.split(sep).map(|x| Value::String(x.to_string())).collect()))
            }
            "emit" | "print" => {
                let v = args.first().cloned().unwrap_or(Value::Null);
                self.outputs.push(v.clone());
                Ok(v)
            }
            "artifact" => {
                let title = args.first().and_then(|v| v.as_str()).unwrap_or("script_artifact").to_string();
                let payload = args.get(1).cloned().unwrap_or(Value::Null);
                let rec = self.ctx.harness.record_artifact(
                    "script_artifact",
                    title,
                    "script_run",
                    None,
                    Some("created by TachibanaScript".into()),
                    payload,
                );
                self.artifacts.push(rec.uri.clone());
                Ok(json!({"id": rec.id, "uri": rec.uri}))
            }
            other => Err(ops::bad(format!("unknown script function `{other}` (use `@{other}(...)` to invoke a Tachibana operation)"))),
        }
    }
}

fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn checked_num_val(x: f64) -> Result<Value> {
    if !x.is_finite() {
        return Err(ops::bad("numeric operation produced non-finite float"));
    }
    if x.fract() == 0.0 && x.abs() < 1e15 {
        Ok(json!(x as i64))
    } else {
        Ok(json!(x))
    }
}

// ---- Bi-directional Compiler: TachibanaScript <-> WorkflowGraph ----------------------------

enum ArgTree {
    Static(Value),
    Expr(String),
    Obj(BTreeMap<String, ArgTree>),
}

impl ArgTree {
    fn from_value(v: &Value) -> Self {
        match v {
            Value::Object(map) => {
                let mut out = BTreeMap::new();
                for (k, child) in map {
                    out.insert(k.clone(), Self::from_value(child));
                }
                Self::Obj(out)
            }
            other => Self::Static(other.clone()),
        }
    }

    fn insert_path(&mut self, path: &str, expr: String) {
        let segs: Vec<&str> = path
            .trim()
            .trim_start_matches('/')
            .split(['.', '/'])
            .filter(|s| !s.is_empty())
            .collect();
        if segs.is_empty() {
            return;
        }
        if !matches!(self, Self::Obj(_)) {
            *self = Self::Obj(BTreeMap::new());
        }
        let mut cur = self;
        for seg in &segs[..segs.len() - 1] {
            if let Self::Obj(map) = cur {
                if !matches!(map.get(*seg), Some(Self::Obj(_))) {
                    map.insert((*seg).to_string(), Self::Obj(BTreeMap::new()));
                }
                let Some(next) = map.get_mut(*seg) else {
                    return;
                };
                cur = next;
            }
        }
        if let Self::Obj(map) = cur {
            map.insert(segs[segs.len() - 1].to_string(), Self::Expr(expr));
        }
    }

    fn render_entries(&self) -> Vec<String> {
        let Self::Obj(map) = self else {
            return Vec::new();
        };
        map.iter()
            .map(|(k, v)| format!("{k}: {}", v.render_value()))
            .collect()
    }

    fn render_value(&self) -> String {
        match self {
            Self::Static(v) => serde_json::to_string(v).unwrap_or_else(|_| "null".into()),
            Self::Expr(e) => e.clone(),
            Self::Obj(_) => format!("{{{}}}", self.render_entries().join(", ")),
        }
    }
}

fn edge_source_expr(e: &GraphEdge) -> String {
    let src_var = e.from_node.replace('-', "_");
    if e.from_path.trim().is_empty() {
        src_var
    } else {
        format!("{src_var}.{}", e.from_path.trim_start_matches('/').replace('/', "."))
    }
}

/// Compiles a `TachibanaScript` into a Lab Visual DAG `WorkflowGraph`.
/// Top-level `let x = <literal>` statements become `Input` nodes, `let y = @op(...)` become
/// `Op` nodes with automatic wires from referenced variables, and `emit(...)` / `artifact(...)`
/// become `Output` nodes!
pub fn script_to_workflow(id: &str, name: &str, source: &str) -> Result<WorkflowGraph> {
    let mut parser = Parser { toks: lex(source)?, pos: 0, depth: 0 };
    let stmts = parser.parse_program()?;
    let mut nodes: Vec<GraphNode> = Vec::new();
    let mut edges: Vec<GraphEdge> = Vec::new();
    let mut var_to_node: HashMap<String, String> = HashMap::new();
    let mut input_fields = Map::new();
    let mut edge_seq = 1usize;

    // Helper: extract variable root + dot-path from an expression (`foo.bar.baz`)
    fn var_path(e: &Expr) -> Option<(String, String)> {
        match e {
            Expr::Var(v) => Some((v.clone(), String::new())),
            Expr::Field(base, f) => {
                let (root, mut path) = var_path(base)?;
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(f);
                Some((root, path))
            }
            _ => None,
        }
    }

    fn literal_value(e: &Expr) -> Option<Value> {
        match e {
            Expr::Literal(v) => Some(v.clone()),
            Expr::Array(items) => {
                let mut out = Vec::new();
                for it in items {
                    out.push(literal_value(it)?);
                }
                Some(Value::Array(out))
            }
            Expr::Object(pairs) => {
                let mut m = Map::new();
                for (k, v) in pairs {
                    m.insert(k.clone(), literal_value(v)?);
                }
                Some(Value::Object(m))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_arg_expr(
        prefix: &str,
        expr: &Expr,
        to_node: &str,
        static_val: &mut Value,
        var_to_node: &HashMap<String, String>,
        edges: &mut Vec<GraphEdge>,
        edge_seq: &mut usize,
    ) {
        if let Some(lit) = literal_value(expr) {
            crate::workflow::set_path(static_val, prefix, lit);
        } else if let Some((src_var, sub_path)) = var_path(expr) {
            if let Some(from_node) = var_to_node.get(&src_var) {
                let from_path = if from_node == "in_params" {
                    if sub_path.is_empty() { src_var } else { format!("{src_var}.{sub_path}") }
                } else {
                    sub_path
                };
                edges.push(GraphEdge {
                    id: format!("e{}", *edge_seq),
                    from_node: from_node.clone(),
                    from_path,
                    to_node: to_node.to_string(),
                    to_arg: prefix.to_string(),
                });
                *edge_seq += 1;
            }
        } else if let Expr::Object(pairs) = expr {
            for (ck, cv) in pairs {
                let child_path = if prefix.is_empty() {
                    ck.clone()
                } else {
                    format!("{prefix}.{ck}")
                };
                collect_arg_expr(&child_path, cv, to_node, static_val, var_to_node, edges, edge_seq);
            }
        }
    }

    let mut op_idx = 0usize;
    for stmt in &stmts {
        match stmt {
            Stmt::Let(var, expr) => {
                if let Some(lit) = literal_value(expr) {
                    input_fields.insert(var.clone(), lit);
                    var_to_node.insert(var.clone(), "in_params".into());
                } else if let Expr::OpCall { op, node, args } = expr {
                    let nid = var.clone();
                    let mut static_val = json!({});
                    for (k, v) in args {
                        collect_arg_expr(k, v, &nid, &mut static_val, &var_to_node, &mut edges, &mut edge_seq);
                    }
                    let col = (op_idx / 3) as f64;
                    let row = (op_idx % 3) as f64;
                    nodes.push(GraphNode {
                        id: nid.clone(),
                        label: format!("{var} (@{op})"),
                        kind: NodeKind::Op,
                        op: Some(op.clone()),
                        node: node.clone().or_else(|| Some("local".into())),
                        arguments: static_val,
                        position: NodePos { x: 320.0 + col * 300.0, y: 60.0 + row * 155.0 },
                        continue_on_error: false,
                    });
                    var_to_node.insert(var.clone(), nid);
                    op_idx += 1;
                }
            }
            Stmt::Expr(Expr::FnCall { name, args }) if matches!(name.as_str(), "emit" | "artifact") => {
                let out_id = format!("out_{}", nodes.len() + 1);
                let out_name = if name == "artifact" {
                    args.first().and_then(literal_value).and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| out_id.clone())
                } else {
                    out_id.clone()
                };
                let mut out_args = json!({"name": out_name});
                let target_arg = if name == "artifact" { args.get(1) } else { args.first() };
                if let Some(arg_expr) = target_arg {
                    if let Expr::Object(pairs) = arg_expr {
                        for (k, v) in pairs {
                            if k != "name" {
                                collect_arg_expr(k, v, &out_id, &mut out_args, &var_to_node, &mut edges, &mut edge_seq);
                            }
                        }
                    } else {
                        collect_arg_expr("value", arg_expr, &out_id, &mut out_args, &var_to_node, &mut edges, &mut edge_seq);
                    }
                }
                nodes.push(GraphNode {
                    id: out_id,
                    label: format!("Output ({out_name})"),
                    kind: NodeKind::Output,
                    op: None,
                    node: None,
                    arguments: out_args,
                    position: NodePos { x: 320.0 + ((op_idx / 3) as f64 + 1.0) * 300.0, y: 140.0 },
                    continue_on_error: false,
                });
            }
            _ => {}
        }
    }

    if !input_fields.is_empty() {
        nodes.insert(
            0,
            GraphNode {
                id: "in_params".into(),
                label: "Script Inputs".into(),
                kind: NodeKind::Input,
                op: None,
                node: None,
                arguments: Value::Object(input_fields),
                position: NodePos { x: 40.0, y: 140.0 },
                continue_on_error: false,
            },
        );
    }

    Ok(WorkflowGraph {
        schema: WORKFLOW_SCHEMA.into(),
        id: id.to_string(),
        name: name.to_string(),
        description: "Compiled from TachibanaScript".into(),
        tags: vec!["script-compiled".into()],
        nodes,
        edges,
        updated_utc: Some(now_utc()),
    })
}

/// Decompiles any Visual DAG `WorkflowGraph` into clean, readable `TachibanaScript` cells!
pub fn workflow_to_script(graph: &WorkflowGraph) -> String {
    let val = crate::workflow::validate_graph(graph);
    let node_map: HashMap<&str, &GraphNode> = graph.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut lines = vec![
        format!("# TachibanaScript exported from workflow `{}` ({})", graph.name, graph.id),
        String::new(),
    ];
    let order: Vec<String> = if val.valid {
        val.waves.into_iter().flatten().collect()
    } else {
        graph.nodes.iter().map(|n| n.id.clone()).collect()
    };
    for nid in order {
        let Some(node) = node_map.get(nid.as_str()) else { continue };
        let incoming: Vec<&GraphEdge> = graph.edges.iter().filter(|e| e.to_node == nid).collect();
        let safe_var = nid.replace('-', "_");
        match node.kind {
            NodeKind::Input => {
                lines.push(format!("# Input: {}", node.label));
                lines.push(format!("let {safe_var} = {}", serde_json::to_string(&node.arguments).unwrap_or_else(|_| "{}".into())));
            }
            NodeKind::Op => {
                let op = node.op.as_deref().unwrap_or("models");
                let target_suffix = node
                    .node
                    .as_deref()
                    .filter(|n| !n.is_empty() && *n != "local")
                    .map(|n| format!("@{n}"))
                    .unwrap_or_default();
                let mut tree = if node.arguments.is_object() {
                    ArgTree::from_value(&node.arguments)
                } else {
                    ArgTree::Obj(BTreeMap::new())
                };
                for e in &incoming {
                    let key = if e.to_arg.trim().is_empty() { "value" } else { e.to_arg.trim() };
                    tree.insert_path(key, edge_source_expr(e));
                }
                lines.push(format!("let {safe_var} = @{op}{target_suffix}({})", tree.render_entries().join(", ")));
            }
            NodeKind::Transform => {
                let mode = node.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("merge");
                let mut tree = if let Some(map) = node.arguments.as_object() {
                    let mut m = BTreeMap::new();
                    for (k, v) in map {
                        if k != "mode" {
                            m.insert(k.clone(), ArgTree::from_value(v));
                        }
                    }
                    ArgTree::Obj(m)
                } else {
                    ArgTree::Obj(BTreeMap::new())
                };
                for e in &incoming {
                    let key = if e.to_arg.trim().is_empty() { "input" } else { e.to_arg.trim() };
                    tree.insert_path(key, edge_source_expr(e));
                }
                lines.push(format!("let {safe_var} = @data_transform(mode: \"{mode}\", config: {{{}}}).output", tree.render_entries().join(", ")));
            }
            NodeKind::Fanout => {
                let op = node.op.as_deref().unwrap_or("tokenize");
                let item_arg = node.arguments.get("item_arg").and_then(|v| v.as_str()).unwrap_or("text");
                let items_expr = incoming
                    .iter()
                    .find(|e| e.to_arg == "items")
                    .map(|e| edge_source_expr(e))
                    .unwrap_or_else(|| {
                        serde_json::to_string(node.arguments.get("items").unwrap_or(&json!([]))).unwrap_or_else(|_| "[]".into())
                    });
                let base = serde_json::to_string(node.arguments.get("base_arguments").unwrap_or(&json!({}))).unwrap_or_else(|_| "{}".into());
                lines.push(format!(
                    "let {safe_var} = @batch_fanout(op: \"{op}\", items: {items_expr}, item_arg: \"{item_arg}\", base_arguments: {base})"
                ));
            }
            NodeKind::Script => {
                let src = node.arguments.get("source").and_then(|v| v.as_str()).unwrap_or("null");
                lines.push(format!("# Script node: {}", node.label));
                for e in &incoming {
                    let expr = edge_source_expr(e);
                    let key = if e.to_arg.is_empty() { "input" } else { &e.to_arg };
                    if !key.contains('.') {
                        lines.push(format!("let {key} = {expr}"));
                    }
                }
                for line in src.lines() {
                    lines.push(line.to_string());
                }
                lines.push(format!("let {safe_var} = null"));
            }
            NodeKind::Branch => {
                let op = node.arguments.get("op").and_then(|v| v.as_str()).unwrap_or("truthy");
                let cmp = serde_json::to_string(node.arguments.get("compare_to").unwrap_or(&Value::Null)).unwrap_or_else(|_| "null".into());
                let val_expr = incoming
                    .iter()
                    .find(|e| e.to_arg == "value" || e.to_arg.is_empty())
                    .map(|e| edge_source_expr(e))
                    .unwrap_or_else(|| "null".into());
                let cond = match op {
                    "eq" => format!("{val_expr} == {cmp}"),
                    "ne" => format!("{val_expr} != {cmp}"),
                    "gt" => format!("{val_expr} > {cmp}"),
                    "gte" => format!("{val_expr} >= {cmp}"),
                    "lt" => format!("{val_expr} < {cmp}"),
                    "lte" => format!("{val_expr} <= {cmp}"),
                    "contains" => format!("contains({val_expr}, {cmp})"),
                    _ => format!("!is_null({val_expr})"),
                };
                lines.push(format!("let {safe_var} = {{matched: ({cond}), value: {val_expr}}}"));
            }
            NodeKind::Output => {
                let out_name = node.arguments.get("name").and_then(|v| v.as_str()).unwrap_or(&nid);
                let has_extra_static = node
                    .arguments
                    .as_object()
                    .map(|m| m.keys().any(|k| k != "name"))
                    .unwrap_or(false);
                if incoming.len() == 1
                    && !has_extra_static
                    && (incoming[0].to_arg.trim().is_empty() || incoming[0].to_arg.trim() == "value")
                {
                    let expr = edge_source_expr(incoming[0]);
                    lines.push(format!("emit({expr})"));
                    lines.push(format!("artifact(\"{out_name}\", {expr})"));
                } else if !incoming.is_empty() || has_extra_static {
                    let mut tree = if let Some(map) = node.arguments.as_object() {
                        let mut m = BTreeMap::new();
                        for (k, v) in map {
                            if k != "name" {
                                m.insert(k.clone(), ArgTree::from_value(v));
                            }
                        }
                        ArgTree::Obj(m)
                    } else {
                        ArgTree::Obj(BTreeMap::new())
                    };
                    for e in &incoming {
                        let key = if e.to_arg.trim().is_empty() { "value" } else { e.to_arg.trim() };
                        tree.insert_path(key, edge_source_expr(e));
                    }
                    let obj_expr = tree.render_value();
                    lines.push(format!("let {safe_var} = {obj_expr}"));
                    lines.push(format!("emit({safe_var})"));
                    lines.push(format!("artifact(\"{out_name}\", {safe_var})"));
                }
            }
        }
    }
    lines.join("\n") + "\n"
}

// ---- Notebooks & Stateful Kernel Manager ---------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotebookCell {
    pub id: String,
    #[serde(default = "default_cell_kind")]
    pub kind: String, // "code" | "markdown"
    pub source: String,
}

fn default_cell_kind() -> String {
    "code".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotebookDoc {
    #[serde(default = "default_nb_schema")]
    pub schema: String,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub cells: Vec<NotebookCell>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_utc: Option<String>,
}

fn default_nb_schema() -> String {
    "tachibana/notebook/v1".into()
}

pub fn builtin_notebooks() -> Vec<NotebookDoc> {
    vec![
        NotebookDoc {
            schema: default_nb_schema(),
            id: "nb-circuit-interp".into(),
            name: "Circuit Interpretability Notebook".into(),
            description: "Multi-cell notebook: probe sites, inspect tokenization, run generation and archive an artifact.".into(),
            tags: vec!["interpretability".into(), "3d".into()],
            cells: vec![
                NotebookCell {
                    id: "c0".into(),
                    kind: "markdown".into(),
                    source: "# Circuit Interpretability Workbench\nProbe activation sites, verify tokenization, run a deterministic forward pass, and capture reusable artifacts in persistent kernel scope.".into(),
                },
                NotebookCell {
                    id: "c1".into(),
                    kind: "code".into(),
                    source: "# Cell 1: Target model & prompt\nlet model = \"tiny-dense\"\nlet prompt = \"The residual stream carries information across transformer layers.\"\nlet sites = @probe_sites(model: model)\nemit(\"Model \" + model + \" probed\")".into(),
                },
                NotebookCell {
                    id: "c2".into(),
                    kind: "code".into(),
                    source: "# Cell 2: Tokenize and run deterministic generation\nlet tok = @tokenize(text: prompt, bos: true)\nlet gen = @generate(model: model, prompt: prompt, max_tokens: 16, seed: 42)\nemit({tokens: len(tok.ids), text: gen.text})".into(),
                },
                NotebookCell {
                    id: "c3".into(),
                    kind: "code".into(),
                    source: "# Cell 3: Record reusable research artifact\nartifact(\"interp_session\", {model: model, prompt: prompt, output: gen.text, n_tokens: len(tok.ids)})".into(),
                },
            ],
            updated_utc: None,
        },
        NotebookDoc {
            schema: default_nb_schema(),
            id: "nb-prompt-sweep".into(),
            name: "Prompt & Precision Sweep Loop".into(),
            description: "Loops over prompts, aggregates token statistics and archives a summary artifact.".into(),
            tags: vec!["sweep".into(), "quant".into()],
            cells: vec![
                NotebookCell {
                    id: "c1".into(),
                    kind: "code".into(),
                    source: "let model = \"tiny-dense\"\nlet prompts = [\"Attention heads route information between positions.\", \"Quantization compresses weights into low-bit representations.\", \"Mixture-of-experts layers activate sparse subnetworks.\"]\nlet rows = []\nfor p in prompts {\n  let t = @tokenize(text: p, bos: true)\n  let g = @generate(model: model, prompt: p, max_tokens: 10, seed: 7)\n  rows = push(rows, {prompt: p, prompt_toks: len(t.ids), text: g.text})\n}\nemit(rows)\nemit(\"Mean prompt tokens: \" + str(round(mean(pluck(rows, \"prompt_toks\")), 2)))".into(),
                },
                NotebookCell {
                    id: "c2".into(),
                    kind: "code".into(),
                    source: "artifact(\"prompt_sweep_rows\", {count: len(rows), rows: rows})".into(),
                },
            ],
            updated_utc: None,
        },
        NotebookDoc {
            schema: default_nb_schema(),
            id: "nb-moe-gearshift".into(),
            name: "MoE Dual-Gear Margin Signal Study".into(),
            description: "Runs the MoE router at two gears and checks whether narrow router margins predict where a higher top-k lowers cross-entropy.".into(),
            tags: vec!["moe".into(), "router".into(), "gearshift".into()],
            cells: vec![
                NotebookCell {
                    id: "c0".into(),
                    kind: "markdown".into(),
                    source: "# MoE Dual-Gear Signal Study\nEvaluates whether the low gear's top-k margin predicts positions where shifting up to the high gear lowers cross-entropy.".into(),
                },
                NotebookCell {
                    id: "c1".into(),
                    kind: "code".into(),
                    source: "let texts = [\n  \"Sparse mixture-of-experts models select a subset of experts per token.\",\n  \"Router margin measures the gap between the k-th and (k+1)-th expert scores.\"\n]\nlet res = @moe_router(model: \"tiny-moe\", texts: texts, spec: {quant: \"fp32\", gears: [1, 2]})\nlet sig = res.report.gear_agreement.signal\nemit({health: res.report.health.verdict, mean_gain: sig.mean_gain, pooled_corr: sig.pooled_rank_corr})\nemit(sig.upshift)".into(),
                },
                NotebookCell {
                    id: "c2".into(),
                    kind: "code".into(),
                    source: "artifact(\"moe_gearshift_study\", {health: res.report.health, signal: sig})".into(),
                },
            ],
            updated_utc: None,
        },
        NotebookDoc {
            schema: default_nb_schema(),
            id: "nb-cluster-scout".into(),
            name: "Cluster Scout & Broadcast".into(),
            description: "Lists online cluster peers and fans one probe out across them.".into(),
            tags: vec!["cluster".into(), "mesh".into()],
            cells: vec![
                NotebookCell {
                    id: "c1".into(),
                    kind: "code".into(),
                    source: "let mesh = @cluster_nodes(refresh: true)\nemit(\"Online nodes: ${mesh.online} / ${mesh.count}\")".into(),
                },
                NotebookCell {
                    id: "c2".into(),
                    kind: "code".into(),
                    source: "let sweep = @cluster_broadcast(op: \"tokenize\", arguments: {text: \"Cluster health probe\"}, nodes: [\"local\"])\nemit(sweep)\nartifact(\"cluster_scout\", sweep)".into(),
                },
            ],
            updated_utc: None,
        },
    ]
}

fn validate_notebook_id(id: &str) -> Result<String> {
    let id = id.trim().to_string();
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) {
        return Err(ops::bad("notebook id must be non-empty ASCII letters, digits, '-' or '_'"));
    }
    Ok(id)
}

fn is_builtin_notebook_id(id: &str) -> bool {
    id.starts_with("nb-") || builtin_notebooks().iter().any(|n| n.id == id)
}

struct KernelEntry {
    owner_id: String,
    last_used_ms: u64,
    last_used_seq: u64,
    vars: HashMap<String, Value>,
}

struct ScriptState {
    dir: Option<PathBuf>,
    saved: HashMap<String, NotebookDoc>,
    kernels: HashMap<String, KernelEntry>,
    use_seq: u64,
}

pub struct ScriptManager {
    state: Mutex<ScriptState>,
}

impl Default for ScriptManager {
    fn default() -> Self {
        Self {
            state: Mutex::new(ScriptState {
                dir: default_notebooks_dir(),
                saved: HashMap::new(),
                kernels: HashMap::new(),
                use_seq: 0,
            }),
        }
    }
}

pub fn default_notebooks_dir() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("notebooks")))
}

impl ScriptManager {
    pub fn set_dir(&self, dir: Option<PathBuf>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.dir = dir;
    }

    pub fn eval_script(
        &self,
        ctx: &Arc<Ctx>,
        caller: &Caller,
        source: &str,
        kernel_id: Option<&str>,
        reset_kernel: bool,
        initial_vars: Option<Map<String, Value>>,
    ) -> Result<ScriptEvalResult> {
        let t0 = Instant::now();
        let clean_kid = kernel_id.map(str::trim).filter(|s| !s.is_empty());
        let persistent = clean_kid.is_some();
        let kid = clean_kid
            .map(str::to_string)
            .unwrap_or_else(|| format!("ephemeral-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]));
        let is_admin = caller.principal.role == Role::Admin;

        let mut env = if persistent {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let next_seq = st.use_seq + 1;
            if let Some(entry) = st.kernels.get_mut(&kid) {
                if !is_admin && entry.owner_id != caller.principal.id {
                    return Err(ops::forbidden(format!(
                        "kernel {kid:?} belongs to another principal"
                    )));
                }
                entry.last_used_ms = now_epoch_ms();
                entry.last_used_seq = next_seq;
                let vars = if reset_kernel {
                    HashMap::new()
                } else {
                    entry.vars.clone()
                };
                st.use_seq = next_seq;
                vars
            } else {
                HashMap::new()
            }
        } else {
            HashMap::new()
        };
        if let Some(vars) = initial_vars {
            for (k, v) in vars {
                env.insert(k, v);
            }
        }

        let mut parser = Parser { toks: lex(source)?, pos: 0, depth: 0 };
        let stmts = parser.parse_program()?;
        let mut ev = EvalCtx {
            ctx,
            caller,
            env,
            outputs: Vec::new(),
            artifacts: Vec::new(),
            steps: 0,
            depth: 0,
        };
        let value = ev.exec_block(&stmts)?;

        if persistent {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.use_seq += 1;
            let seq = st.use_seq;
            let now_ms = now_epoch_ms();
            if let Some(existing) = st.kernels.get_mut(&kid) {
                if !is_admin && existing.owner_id != caller.principal.id {
                    return Err(ops::forbidden(format!(
                        "kernel {kid:?} belongs to another principal"
                    )));
                }
                existing.vars = ev.env.clone();
                existing.last_used_ms = now_ms;
                existing.last_used_seq = seq;
            } else {
                if st.kernels.len() >= MAX_KERNELS {
                    if let Some(lru_key) = st
                        .kernels
                        .iter()
                        .min_by_key(|(_, e)| (e.last_used_ms, e.last_used_seq))
                        .map(|(k, _)| k.clone())
                    {
                        st.kernels.remove(&lru_key);
                    }
                }
                st.kernels.insert(
                    kid.clone(),
                    KernelEntry {
                        owner_id: caller.principal.id.clone(),
                        last_used_ms: now_ms,
                        last_used_seq: seq,
                        vars: ev.env.clone(),
                    },
                );
            }
        }

        Ok(ScriptEvalResult {
            kernel_id: kid,
            duration_ms: t0.elapsed().as_millis() as u64,
            value,
            outputs: ev.outputs,
            artifacts: ev.artifacts,
            variables: ev.env,
        })
    }

    pub fn save_notebook(&self, caller: &Caller, mut nb: NotebookDoc) -> Result<NotebookDoc> {
        let id = validate_notebook_id(&nb.id)?;
        if is_builtin_notebook_id(&id) && caller.principal.role != Role::Admin {
            return Err(ops::forbidden(format!(
                "only admin may overwrite built-in notebook {id:?}"
            )));
        }
        nb.id = id.clone();
        nb.schema = default_nb_schema();
        nb.updated_utc = Some(now_utc());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(dir) = &st.dir {
            std::fs::create_dir_all(dir)?;
            ops::write_atomic(&dir.join(format!("{id}.tnb.json")), &serde_json::to_vec_pretty(&nb)?)?;
        }
        st.saved.insert(id, nb.clone());
        Ok(nb)
    }

    pub fn load_notebook(&self, id: &str) -> Result<NotebookDoc> {
        let id = validate_notebook_id(id)?;
        {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(n) = st.saved.get(&id) {
                return Ok(n.clone());
            }
            if let Some(dir) = &st.dir {
                let p = dir.join(format!("{id}.tnb.json"));
                if p.exists() {
                    let raw = std::fs::read_to_string(&p)
                        .with_context(|| format!("reading notebook {}", p.display()))?;
                    return Ok(serde_json::from_str(&raw)?);
                }
            }
        }
        builtin_notebooks()
            .into_iter()
            .find(|n| n.id == id)
            .ok_or_else(|| ops::bad(format!("unknown notebook {id:?}")))
    }

    pub fn list_notebooks(&self) -> (Vec<Value>, Vec<String>) {
        self.list_notebooks_for("", true)
    }

    pub fn list_notebooks_for(&self, principal_id: &str, is_admin: bool) -> (Vec<Value>, Vec<String>) {
        let mut by_id: HashMap<String, (NotebookDoc, bool)> = HashMap::new();
        for b in builtin_notebooks() {
            by_id.insert(b.id.clone(), (b, true));
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(dir) = &st.dir {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.file_name().and_then(|n| n.to_str()).map(|s| s.ends_with(".tnb.json")).unwrap_or(false) {
                        if let Ok(raw) = std::fs::read_to_string(&p) {
                            if let Ok(nb) = serde_json::from_str::<NotebookDoc>(&raw) {
                                by_id.insert(nb.id.clone(), (nb, false));
                            }
                        }
                    }
                }
            }
        }
        for (id, nb) in &st.saved {
            by_id.insert(id.clone(), (nb.clone(), false));
        }
        let mut rows: Vec<Value> = by_id
            .into_values()
            .map(|(n, builtin)| {
                json!({
                    "id": n.id,
                    "name": n.name,
                    "description": n.description,
                    "tags": n.tags,
                    "cells": n.cells.len(),
                    "builtin": builtin,
                    "updated_utc": n.updated_utc,
                })
            })
            .collect();
        rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        let mut kernels: Vec<String> = st
            .kernels
            .iter()
            .filter(|(_, e)| is_admin || e.owner_id == principal_id)
            .map(|(k, _)| k.clone())
            .collect();
        kernels.sort();
        (rows, kernels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidirectional_script_workflow_compile() {
        let src = r#"
            let model = "tiny-dense"
            let prompt = "Hello Wired"
            let tok = @tokenize(text: prompt, bos: true)
            emit(tok.ids)
        "#;
        let wf = script_to_workflow("sc1", "Compiled", src).unwrap();
        assert_eq!(wf.nodes.len(), 3);
        assert!(wf.edges.len() >= 2);
        let back = workflow_to_script(&wf);
        assert!(back.contains("@tokenize"));
        assert!(back.contains("emit("));
    }

    #[test]
    fn parser_depth_limit_and_template_scanner_work() {
        let deep = "(".repeat(80) + "1" + &")".repeat(80);
        assert!(validate_source(&deep).is_err());

        assert!(scan_template_expr_end(" {a: 1}.a } rest") == Some(10));
        assert!(scan_template_expr_end(" \"}\" } rest") == Some(5));
        assert!(scan_template_expr_end(" \"unclosed") .is_none());

        assert!(validate_notebook_id("../etc/passwd").is_err());
        assert!(validate_notebook_id("nb-valid_1").is_ok());
    }

    #[test]
    fn workflow_to_script_preserves_nested_args_and_multi_edge_outputs() {
        let cluster = crate::workflow::builtin_workflows()
            .into_iter()
            .find(|g| g.id == "tpl-cluster-fanout")
            .unwrap();
        let code = workflow_to_script(&cluster);
        assert!(code.contains("model: in_cfg.model"));
        assert!(code.contains("prompt: in_cfg.prompt"));
        assert!(code.contains("ranked: rank"));
        assert!(code.contains("aggregate: mesh.aggregate"));
        assert!(validate_source(&code).is_ok(), "generated script should parse cleanly:\n{code}");
    }
}
