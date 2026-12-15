//! Declarative multi-family `ChatTemplate` engine (Lain NAVI, ChatML, Llama-3, Gemma,
//! Mistral, Plain, and pure-Rust Jinja2-subset evaluation for HuggingFace `tokenizer_config.json`
//! and GGUF `tokenizer.chat_template` strings).

use serde::{Deserialize, Serialize};

/// One turn/message in a structured chat conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into() }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Prompt formatting template decoupled from any single model family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChatTemplate {
    /// `<|sys|>…<|end|>\n<|user|>…<|end|>\n<|lain|>…<|end|>\n`
    LainNavi,
    /// `<|im_start|>role\ncontent<|im_end|>\n` (Qwen2 / Qwen3 / OpenHermes / SmolLM)
    ChatMl,
    /// Llama-3 header format (`<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`)
    Llama3,
    /// Gemma / Gemma2 / Gemma3 (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`)
    Gemma,
    /// Mistral / Mixtral (`[INST] ... [/INST]`)
    Mistral,
    /// Raw `role: content\n` fallback
    Plain,
    /// Custom Jinja2-subset template (from `tokenizer_config.json` or GGUF `tokenizer.chat_template`)
    Jinja { template: String, bos_token: String, eos_token: String },
}

impl ChatTemplate {
    /// Picks the canonical built-in template for an architecture/model family name.
    pub fn for_family(family: &str) -> Self {
        let f = family.to_ascii_lowercase();
        if f == "lain64" || f == "lain" {
            ChatTemplate::LainNavi
        } else if f.starts_with("qwen")
            || f == "dflash"
            || f.starts_with("inkling")
            || f == "chatml"
            || f.starts_with("phi3")
            || f.starts_with("phi4")
        {
            ChatTemplate::ChatMl
        } else if f == "llama" || f.starts_with("llama3") {
            ChatTemplate::Llama3
        } else if f.starts_with("gemma") {
            ChatTemplate::Gemma
        } else if f == "mistral" || f == "mixtral" {
            ChatTemplate::Mistral
        } else {
            ChatTemplate::Plain
        }
    }

    /// Renders `messages` into a prompt string. When `add_generation_prompt` is true, appends
    /// the assistant turn header.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        match self {
            ChatTemplate::LainNavi => {
                let mut s = String::new();
                for m in messages {
                    match m.role.as_str() {
                        "system" => s.push_str(&format!("<|sys|>{}<|end|>\n", m.content)),
                        "user" => s.push_str(&format!("<|user|>{}<|end|>\n", m.content)),
                        _ => s.push_str(&format!("<|lain|>{}<|end|>\n", m.content)),
                    }
                }
                if add_generation_prompt {
                    s.push_str("<|lain|>");
                }
                s
            }
            ChatTemplate::ChatMl => {
                let mut s = String::new();
                for m in messages {
                    s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
                }
                if add_generation_prompt {
                    s.push_str("<|im_start|>assistant\n");
                }
                s
            }
            ChatTemplate::Llama3 => {
                let mut s = String::from("<|begin_of_text|>");
                for m in messages {
                    s.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content));
                }
                if add_generation_prompt {
                    s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
                s
            }
            ChatTemplate::Gemma => {
                let mut s = String::new();
                let mut pending_sys = String::new();
                for m in messages {
                    if m.role == "system" {
                        if !pending_sys.is_empty() {
                            pending_sys.push('\n');
                        }
                        pending_sys.push_str(&m.content);
                        continue;
                    }
                    let role = if m.role == "assistant" { "model" } else { "user" };
                    s.push_str(&format!("<start_of_turn>{role}\n"));
                    if role == "user" && !pending_sys.is_empty() {
                        s.push_str(&pending_sys);
                        s.push_str("\n\n");
                        pending_sys.clear();
                    }
                    s.push_str(&m.content);
                    s.push_str("<end_of_turn>\n");
                }
                if add_generation_prompt {
                    s.push_str("<start_of_turn>model\n");
                }
                s
            }
            ChatTemplate::Mistral => {
                let mut s = String::from("<s>");
                let mut sys = String::new();
                for m in messages {
                    match m.role.as_str() {
                        "system" => {
                            if !sys.is_empty() {
                                sys.push('\n');
                            }
                            sys.push_str(&m.content);
                        }
                        "user" => {
                            if !sys.is_empty() {
                                s.push_str(&format!("[INST] {}\n\n{} [/INST]", sys, m.content));
                                sys.clear();
                            } else {
                                s.push_str(&format!("[INST] {} [/INST]", m.content));
                            }
                        }
                        _ => s.push_str(&format!(" {}</s>", m.content)),
                    }
                }
                s
            }
            ChatTemplate::Plain => {
                let mut s = String::new();
                for m in messages {
                    s.push_str(&format!("{}: {}\n", m.role, m.content));
                }
                if add_generation_prompt {
                    s.push_str("assistant: ");
                }
                s
            }
            ChatTemplate::Jinja { template, bos_token, eos_token } => {
                render_jinja_subset(template, messages, add_generation_prompt, bos_token, eos_token)
            }
        }
    }
}

// ---- Lean Pure-Rust Jinja2-Subset Renderer (Zero external deps, wasm32-clean) ------------

#[derive(Debug, Clone)]
enum JToken {
    Text(String),
    Expr(String),
    Tag(String),
}

fn tokenize_jinja(src: &str) -> Vec<JToken> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut trim_next_leading = false;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'{' && (bytes[i + 1] == b'{' || bytes[i + 1] == b'%') {
            let is_expr = bytes[i + 1] == b'{';
            let end_marker = if is_expr { "}}" } else { "%}" };
            if let Some(rel) = src[i + 2..].find(end_marker) {
                let inner_raw = &src[i + 2..i + 2 + rel];
                let trim_prev = inner_raw.starts_with('-');
                let trim_after = inner_raw.ends_with('-');
                if trim_prev {
                    if let Some(JToken::Text(prev)) = out.last_mut() {
                        *prev = prev.trim_end().to_string();
                    }
                }
                let inner = inner_raw.trim_start_matches('-').trim_end_matches('-').trim().to_string();
                out.push(if is_expr { JToken::Expr(inner) } else { JToken::Tag(inner) });
                trim_next_leading = trim_after;
                i = i + 2 + rel + 2;
                continue;
            }
        }
        let next = src[i..].find("{{").into_iter().chain(src[i..].find("{%")).min().unwrap_or(src.len() - i);
        let chunk = &src[i..i + next.max(1)];
        let text = if trim_next_leading {
            trim_next_leading = false;
            chunk.trim_start().to_string()
        } else {
            chunk.to_string()
        };
        if !text.is_empty() {
            out.push(JToken::Text(text));
        }
        i += next.max(1);
    }
    out
}

struct JinjaEnv<'a> {
    messages: &'a [ChatMessage],
    add_generation_prompt: bool,
    bos_token: &'a str,
    eos_token: &'a str,
    loop_var: Option<(String, &'a ChatMessage, usize, usize)>,
}

impl<'a> JinjaEnv<'a> {
    fn eval_str(&self, expr: &str) -> String {
        let e = expr.trim();
        // String literal ('...' or "...")
        if e.len() >= 2 && ((e.starts_with('\'') && e.ends_with('\'')) || (e.starts_with('"') && e.ends_with('"'))) {
            return unescape_str(&e[1..e.len() - 1]);
        }
        // Simple `+` concatenation outside quotes
        if let Some(parts) = split_top_level(e, "+") {
            if parts.len() > 1 {
                return parts.into_iter().map(|p| self.eval_str(&p)).collect();
            }
        }
        if let Some(stripped) = e.strip_suffix("|trim").or_else(|| e.strip_suffix("| trim")) {
            return self.eval_str(stripped).trim().to_string();
        }
        match e {
            "bos_token" => self.bos_token.to_string(),
            "eos_token" => self.eos_token.to_string(),
            _ => {
                if let Some((var, msg, _, _)) = &self.loop_var {
                    if e == format!("{var}.role") || e == format!("{var}['role']") || e == format!("{var}[\"role\"]") {
                        return msg.role.clone();
                    }
                    if e == format!("{var}.content") || e == format!("{var}['content']") || e == format!("{var}[\"content\"]") {
                        return msg.content.clone();
                    }
                }
                String::new()
            }
        }
    }

    fn eval_bool(&self, expr: &str) -> bool {
        let e = expr.trim();
        if let Some(parts) = split_top_level(e, " or ") {
            if parts.len() > 1 {
                return parts.iter().any(|p| self.eval_bool(p));
            }
        }
        if let Some(parts) = split_top_level(e, " and ") {
            if parts.len() > 1 {
                return parts.iter().all(|p| self.eval_bool(p));
            }
        }
        if let Some(rest) = e.strip_prefix("not ") {
            return !self.eval_bool(rest);
        }
        if let Some((l, r)) = e.split_once("==") {
            return self.eval_str(l) == self.eval_str(r);
        }
        if let Some((l, r)) = e.split_once("!=") {
            return self.eval_str(l) != self.eval_str(r);
        }
        match e {
            "true" | "True" => true,
            "false" | "False" => false,
            "add_generation_prompt" => self.add_generation_prompt,
            "loop.first" => self.loop_var.as_ref().map_or(false, |(_, _, idx, _)| *idx == 0),
            "loop.last" => self.loop_var.as_ref().map_or(false, |(_, _, idx, len)| *idx + 1 == *len),
            _ => !self.eval_str(e).is_empty(),
        }
    }
}

fn unescape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('\'') => out.push('\''),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn split_top_level(s: &str, sep: &str) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    let mut in_sq = false;
    let mut in_dq = false;
    let mut start = 0;
    let b = s.as_bytes();
    let sb = sep.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && (in_sq || in_dq) {
            i += 2;
            continue;
        }
        if b[i] == b'\'' && !in_dq {
            in_sq = !in_sq;
        } else if b[i] == b'"' && !in_sq {
            in_dq = !in_dq;
        } else if !in_sq && !in_dq && i + sb.len() <= b.len() && &b[i..i + sb.len()] == sb {
            parts.push(s[start..i].to_string());
            i += sb.len();
            start = i;
            continue;
        }
        i += 1;
    }
    parts.push(s[start..].to_string());
    (parts.len() > 1).then_some(parts)
}

const MAX_TEMPLATE_DEPTH: usize = 64;

fn exec_tokens(tokens: &[JToken], env: &mut JinjaEnv<'_>, out: &mut String, depth: usize) {
    if depth >= MAX_TEMPLATE_DEPTH {
        return;
    }
    let mut i = 0;
    while i < tokens.len() {
        match &tokens[i] {
            JToken::Text(t) => {
                out.push_str(t);
                i += 1;
            }
            JToken::Expr(e) => {
                out.push_str(&env.eval_str(e));
                i += 1;
            }
            JToken::Tag(tag) => {
                if let Some(rest) = tag.strip_prefix("for ") {
                    let var = rest.split_whitespace().next().unwrap_or("message").to_string();
                    let end = find_matching(tokens, i + 1, "for ", "endfor");
                    let body = &tokens[i + 1..end];
                    let len = env.messages.len();
                    let prev = env.loop_var.take();
                    for (idx, msg) in env.messages.iter().enumerate() {
                        env.loop_var = Some((var.clone(), msg, idx, len));
                        exec_tokens(body, env, out, depth + 1);
                    }
                    env.loop_var = prev;
                    i = (end + 1).min(tokens.len());
                } else if let Some(cond) = tag.strip_prefix("if ") {
                    let (branches, end) = split_if_branches(tokens, i, cond);
                    for (branch_cond, slice) in branches {
                        if branch_cond.map_or(true, |c| env.eval_bool(c)) {
                            exec_tokens(slice, env, out, depth + 1);
                            break;
                        }
                    }
                    i = (end + 1).min(tokens.len());
                } else {
                    i += 1;
                }
            }
        }
    }
}

fn find_matching(tokens: &[JToken], start: usize, open_prefix: &str, close_tag: &str) -> usize {
    let mut depth = 1usize;
    for (idx, t) in tokens.iter().enumerate().skip(start) {
        if let JToken::Tag(tag) = t {
            if tag.starts_with(open_prefix) {
                depth += 1;
            } else if tag == close_tag {
                depth -= 1;
                if depth == 0 {
                    return idx;
                }
            }
        }
    }
    tokens.len()
}

fn split_if_branches<'a>(tokens: &'a [JToken], start: usize, first_cond: &'a str) -> (Vec<(Option<&'a str>, &'a [JToken])>, usize) {
    let mut branches = Vec::new();
    let mut cur_cond: Option<&'a str> = Some(first_cond);
    let mut cur_start = start + 1;
    let mut depth = 1usize;
    for (idx, t) in tokens.iter().enumerate().skip(start + 1) {
        if let JToken::Tag(tag) = t {
            if tag.starts_with("if ") {
                depth += 1;
            } else if tag == "endif" {
                depth -= 1;
                if depth == 0 {
                    branches.push((cur_cond, &tokens[cur_start..idx]));
                    return (branches, idx);
                }
            } else if depth == 1 {
                if let Some(c) = tag.strip_prefix("elif ") {
                    branches.push((cur_cond, &tokens[cur_start..idx]));
                    cur_cond = Some(c);
                    cur_start = idx + 1;
                } else if tag == "else" {
                    branches.push((cur_cond, &tokens[cur_start..idx]));
                    cur_cond = None;
                    cur_start = idx + 1;
                }
            }
        }
    }
    branches.push((cur_cond, &tokens[cur_start..]));
    (branches, tokens.len())
}

fn render_jinja_subset(template: &str, messages: &[ChatMessage], add_generation_prompt: bool, bos_token: &str, eos_token: &str) -> String {
    let tokens = tokenize_jinja(template);
    let mut env = JinjaEnv { messages, add_generation_prompt, bos_token, eos_token, loop_var: None };
    let mut out = String::new();
    exec_tokens(&tokens, &mut env, &mut out, 0);
    out
}

/// Splits inline reasoning blocks (`<think>...</think>`, `<thought>...</thought>`, or
/// `<reasoning>...</reasoning>`) emitted by reasoning models such as Qwen4 or Inkling 2 Mini
/// when an upstream server does not separate `reasoning_content`.
///
/// Returns `(reasoning, visible_content)`. If a reasoning tag is opened but never closed
/// (for instance when generation hits `max_tokens` mid-thought), the text after the opening
/// tag is returned as `reasoning` and any text before it as `visible_content`.
pub fn split_reasoning(text: &str) -> (Option<String>, String) {
    const TAGS: [(&str, &str); 3] = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<reasoning>", "</reasoning>"),
    ];
    let mut reasoning_parts: Vec<&str> = Vec::new();
    let mut visible = String::new();
    let mut rest = text;

    while !rest.is_empty() {
        let next = TAGS
            .iter()
            .filter_map(|&(open, close)| rest.find(open).map(|pos| (pos, open, close)))
            .min_by_key(|&(pos, _, _)| pos);
        let Some((pos, open, close)) = next else {
            visible.push_str(rest);
            break;
        };
        visible.push_str(&rest[..pos]);
        let after_open = &rest[pos + open.len()..];
        if let Some(end) = after_open.find(close) {
            let chunk = after_open[..end].trim();
            if !chunk.is_empty() {
                reasoning_parts.push(chunk);
            }
            rest = &after_open[end + close.len()..];
        } else {
            let chunk = after_open.trim();
            if !chunk.is_empty() {
                reasoning_parts.push(chunk);
            }
            break;
        }
    }

    if reasoning_parts.is_empty() {
        (None, text.to_string())
    } else {
        let visible_trimmed = visible.trim_start_matches(['\n', '\r']).to_string();
        (Some(reasoning_parts.join("\n\n")), visible_trimmed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_jinja_subset_render_standard_templates() {
        let msgs = vec![ChatMessage::system("Be concise."), ChatMessage::user("Who are you?")];

        assert_eq!(
            ChatTemplate::LainNavi.render(&msgs, true),
            "<|sys|>Be concise.<|end|>\n<|user|>Who are you?<|end|>\n<|lain|>"
        );
        assert_eq!(
            ChatTemplate::ChatMl.render(&msgs, true),
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(ChatTemplate::Llama3.render(&msgs, true).contains("<|start_header_id|>assistant<|end_header_id|>"));
        assert!(ChatTemplate::Gemma.render(&msgs, true).contains("<start_of_turn>model\n"));

        let jinja = ChatTemplate::Jinja {
            template: "{{ bos_token }}{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}".into(),
            bos_token: "<s>".into(),
            eos_token: "</s>".into(),
        };
        assert_eq!(
            jinja.render(&msgs, true),
            "<s><|system|>Be concise.<|end|>\n<|user|>Who are you?<|end|>\n<|assistant|>"
        );
    }

    #[test]
    fn jinja_single_quote_and_deep_nesting_do_not_panic_or_overflow() {
        let msgs = vec![ChatMessage::user("hi")];
        let single_quote = ChatTemplate::Jinja {
            template: "{{ ' }}{{ \" }}{{ \"'\" }}".into(),
            bos_token: "".into(),
            eos_token: "".into(),
        };
        assert_eq!(single_quote.render(&msgs, false), "'");

        let depth = 128;
        let deep = format!(
            "{}INNER{}",
            "{% if true %}".repeat(depth),
            "{% endif %}".repeat(depth)
        );
        let deep_tpl = ChatTemplate::Jinja {
            template: deep,
            bos_token: "".into(),
            eos_token: "".into(),
        };
        let rendered = deep_tpl.render(&msgs, false);
        assert!(!rendered.contains("INNER"), "depth guard should stop past MAX_TEMPLATE_DEPTH");
    }
}
