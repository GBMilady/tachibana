//! Prompt records and their three templates.
//!
//! * **raw**: `{"prompt": "…"}`, `{"text": "…"}` or a bare JSON string; a `.txt` file gives
//!   one raw prompt per non-empty line (`\n` in a line is a newline).
//! * **messages**: `{"messages": [{"role", "content"}, …]}`, rendered exactly as
//!   `render_jsonl_record` (`train_lain.py:176-183`) and opened for Lain's next turn. A
//!   record that already ends with a Lain turn has it cut off and kept as the `reference`,
//!   which is what `eval_lain.py:121-126` does with `rfind("<|lain|>")`.
//! * **chat**: `{"chat": {"config"?, "memory"?, "history"?: [{"user", "lain"}], "user"}}`,
//!   composed by `chat::Conversation` so the system turn carries the agent-memory card the
//!   cartridge would build (history turns run through the heuristics and the tag parser
//!   first, as they would have in a live chat).
//!
//! Every prompt ends up as token IDs with a leading `<|bos|>`, so the runners never touch
//! text again.

use crate::chat::session::{base_config, ConfigSpec, MemoryFile};
use crate::chat::{Conversation, KvMode};
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Template {
    Raw,
    Messages,
    Chat,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Msg {
    /// `system`, `user` or `lain`.
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct Prompt {
    pub id: String,
    pub template: Template,
    /// The prompt as fed, without the leading `<|bos|>`.
    pub text: String,
    /// With the leading `<|bos|>`.
    pub tokens: Vec<u32>,
    /// The turns before Lain's reply, for `messages` and `chat` prompts: what a corpus
    /// record needs in front of the generated turn.
    pub messages: Option<Vec<Msg>>,
    /// The reply the source record held, when it had one.
    pub reference: Option<String>,
}

fn d_chat_ctx() -> usize {
    512
}

/// How records are read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptOptions {
    /// For raw text that already contains `<|lain|>`: cut at the last one and keep the rest
    /// as the reference (`eval_lain.py:123-126`). `messages` records are always cut.
    #[serde(default)]
    pub cut_at_last_lain: bool,
    /// Context cap used to compose `chat` records (their card and history budget).
    #[serde(default = "d_chat_ctx")]
    pub chat_ctx: usize,
    /// Keep at most this many prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prompts: Option<usize>,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self { cut_at_last_lain: false, chat_ctx: d_chat_ctx(), max_prompts: None }
    }
}

/// A prompt file: `.jsonl` (one record per line), `.json` (an array, or `{"prompts": […]}`
/// as `eval_prompts.json`), or `.txt` (one raw prompt per line). A path starting with `~/`
/// is expanded; a relative one is resolved against the base directory given to the loader.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptSource {
    pub path: String,
    #[serde(flatten)]
    pub options: PromptOptions,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRecord {
    #[serde(default)]
    config: ConfigSpec,
    #[serde(default)]
    memory: Option<MemoryFile>,
    #[serde(default)]
    history: Vec<HistoryTurn>,
    user: String,
}

#[derive(Debug, Clone, Deserialize)]
struct HistoryTurn {
    user: String,
    lain: String,
}

fn role_of(raw: &str) -> Option<&'static str> {
    match raw.to_lowercase().as_str() {
        "system" | "sys" => Some("system"),
        "user" => Some("user"),
        "lain" | "assistant" => Some("lain"),
        _ => None,
    }
}

fn role_tag(role: &str) -> &'static str {
    match role {
        "system" => "<|sys|>",
        "user" => "<|user|>",
        _ => "<|lain|>",
    }
}

/// `"\n".join(f"{role}{content}<|end|>")` over the context, then Lain's turn opened.
pub fn render_open(context: &[Msg]) -> String {
    let mut s: String = context.iter().map(|m| format!("{}{}<|end|>", role_tag(&m.role), m.content)).collect::<Vec<_>>().join("\n");
    if !s.is_empty() {
        s.push('\n');
    }
    s.push_str("<|lain|>");
    s
}

fn record_id(v: &Value, fallback: &str) -> String {
    match v.get("id") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => fallback.to_string(),
    }
}

/// One record to a prompt. `fallback_id` names it when it carries no `id`.
pub fn prompt_from_value(v: &Value, fallback_id: &str, tok: &Tokenizer, opt: &PromptOptions) -> Result<Prompt> {
    let id = record_id(v, fallback_id);
    let raw = |text: &str| -> Prompt {
        let (text, reference) = match (opt.cut_at_last_lain, text.rfind("<|lain|>")) {
            (true, Some(cut)) => {
                let head = &text[..cut + "<|lain|>".len()];
                let rest = text[cut + "<|lain|>".len()..].trim_end();
                let rest = rest.strip_suffix("<|end|>").unwrap_or(rest);
                (head.to_string(), (!rest.is_empty()).then(|| rest.to_string()))
            }
            _ => (text.to_string(), None),
        };
        Prompt { id: id.clone(), template: Template::Raw, tokens: tok.encode(&text, true, false), text, messages: None, reference }
    };
    if let Some(s) = v.as_str() {
        return Ok(raw(s));
    }
    if let Some(chat) = v.get("chat") {
        let rec: ChatRecord = serde_json::from_value(chat.clone()).with_context(|| format!("{id}: chat record"))?;
        let mut cfg = base_config(opt.chat_ctx);
        // one prompt, no KV session to fold into: compose by whole turns
        cfg.kv_mode = KvMode::Prefix;
        rec.config.apply(&mut cfg).map_err(|e| anyhow!("{id}: {e}"))?;
        let mut conv = Conversation::new(cfg);
        if let Some(m) = &rec.memory {
            conv.memory = m.to_memory().map_err(|e| anyhow!("{id}: memory: {e}"))?;
        }
        for (i, h) in rec.history.iter().enumerate() {
            conv.scripted_turn(tok, &h.user, &h.lain).map_err(|e| anyhow!("{id}: history turn {i}: {e}"))?;
        }
        let prep = conv.begin_user_turn(tok, &rec.user).map_err(|e| anyhow!("{id}: {e}"))?;
        let turn = conv.turns.last().expect("turn just opened");
        if turn.folded.is_some() {
            bail!("{id}: the chat prompt does not fit a {}-token context", opt.chat_ctx);
        }
        let mut messages = Vec::new();
        let sys: Vec<&str> = [conv.cfg.system.trim(), turn.card.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
        if !sys.is_empty() {
            messages.push(Msg { role: "system".into(), content: sys.join(" ") });
        }
        let past: Vec<&crate::chat::Turn> = conv.turns[..conv.turns.len() - 1].iter().filter(|t| t.notice.is_none()).collect();
        for t in &past[past.len() - turn.turns_in_context..] {
            messages.push(Msg { role: "user".into(), content: t.user.clone() });
            messages.push(Msg { role: "lain".into(), content: t.raw.clone() });
        }
        messages.push(Msg { role: "user".into(), content: rec.user.clone() });
        let text = tok.decode(&prep.tokens[1..]);
        return Ok(Prompt { id, template: Template::Chat, text, tokens: prep.tokens, messages: Some(messages), reference: None });
    }
    // `text` wins over `messages`, as render_jsonl_record
    if let Some(s) = v.get("text").and_then(|x| x.as_str()) {
        return Ok(raw(s));
    }
    if let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) {
        let mut context = Vec::new();
        for m in msgs {
            let Some(role) = m.get("role").and_then(|r| r.as_str()).and_then(role_of) else { continue };
            let content = m.get("content").and_then(|c| c.as_str()).ok_or_else(|| anyhow!("{id}: message without string content"))?;
            context.push(Msg { role: role.into(), content: content.to_string() });
        }
        let reference = match context.last() {
            Some(m) if m.role == "lain" => context.pop().map(|m| m.content),
            _ => None,
        };
        if context.is_empty() {
            bail!("{id}: no messages before Lain's turn");
        }
        let text = render_open(&context);
        return Ok(Prompt { id, template: Template::Messages, tokens: tok.encode(&text, true, false), text, messages: Some(context), reference });
    }
    if let Some(s) = v.get("prompt").and_then(|x| x.as_str()) {
        return Ok(raw(s));
    }
    bail!("{id}: a prompt record needs 'prompt', 'text', 'messages' or 'chat'")
}

/// Records to prompts; IDs must be unique because cell keys are built from them.
pub fn prompts_from_values(values: &[Value], id_prefix: &str, tok: &Tokenizer, opt: &PromptOptions) -> Result<Vec<Prompt>> {
    let mut out = Vec::with_capacity(values.len());
    let mut seen = std::collections::HashSet::new();
    for (i, v) in values.iter().enumerate() {
        if opt.max_prompts.map(|m| out.len() >= m).unwrap_or(false) {
            break;
        }
        let p = prompt_from_value(v, &format!("{id_prefix}:{}", i + 1), tok, opt)?;
        if p.tokens.len() < 2 {
            bail!("{}: empty prompt", p.id);
        }
        if !seen.insert(p.id.clone()) {
            bail!("prompt id {:?} appears twice; ids must be unique", p.id);
        }
        out.push(p);
    }
    if out.is_empty() {
        bail!("no prompts");
    }
    Ok(out)
}

/// Reads the records of a prompt file without interpreting them.
pub fn read_records(path: &Path) -> Result<Vec<Value>> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let name = path.display();
    Ok(match ext.as_str() {
        "jsonl" => {
            let mut v = Vec::new();
            for (i, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                v.push(serde_json::from_str(line).with_context(|| format!("{name}:{}: not JSON", i + 1))?);
            }
            v
        }
        "json" => match serde_json::from_str::<Value>(&raw).with_context(|| format!("parsing {name}"))? {
            Value::Array(a) => a,
            Value::Object(mut o) => match o.remove("prompts") {
                Some(Value::Array(a)) => a,
                _ => bail!("{name}: expected an array or an object with a 'prompts' array"),
            },
            _ => bail!("{name}: expected an array or an object with a 'prompts' array"),
        },
        "txt" | "" => raw.lines().filter(|l| !l.trim().is_empty()).map(|l| Value::String(l.replace("\\n", "\n"))).collect(),
        other => bail!("{name}: unsupported prompt file type .{other} (use .jsonl, .json or .txt)"),
    })
}

pub fn load_prompts(src: &PromptSource, base: Option<&Path>, tok: &Tokenizer) -> Result<Vec<Prompt>> {
    let path = crate::registry::expand_home(&src.path);
    let path = match base {
        Some(b) if path.is_relative() => b.join(path),
        _ => path,
    };
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "prompts".into());
    let records = read_records(&path)?;
    prompts_from_values(&records, &stem, tok, &src.options).with_context(|| format!("{}", path.display()))
}
