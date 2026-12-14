// The thinking levels a model takes, from its own chat template (in its GGUF's metadata): the template declares them,
// often listing them outright (Qwen4: xhigh, high, low and off). Found when the model is pulled, kept in its record,
// and reported to apps (control.rs), so they're known without the model ever being loaded.
//
// Each name the template itself spells out is tried as its reasoning effort, the way llama.cpp tries its own fixed
// list when it loads a model: a name is a level when the template takes it (it doesn't raise) and renders differently
// from a name it doesn't know. A level some templates take only with thinking off (Qwen4's "off") is tried that way
// too. The default is the level that renders the same as asking for none.

use minijinja::{Environment, Error, ErrorKind, Value, context};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A model's thinking levels, as its template names them, in the order it names them, and the one it uses unasked.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Thinking {
    pub values: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
}

/// A name no template takes, to see what a template does with one it doesn't know.
const UNKNOWN: &str = "apollo-unknown-level";

/// The levels a downloaded model's template declares (empty when it declares none, or its file can't be read).
pub fn read(paths: &crate::paths::Paths, id: &str) -> Thinking {
    crate::cache::model_file(paths, id).and_then(|f| of_file(&f)).unwrap_or_default()
}

/// The levels in a model file's chat template; None when it has no template or takes no levels.
pub fn of_file(path: &Path) -> Option<Thinking> {
    let meta = crate::gguf::metadata(path).ok()?;
    match meta.get("tokenizer.chat_template") {
        Some(crate::gguf::Value::Str(t)) => of_template(t),
        _ => None,
    }
}

pub fn of_template(template: &str) -> Option<Thinking> {
    if !template.contains("reasoning_effort") && !template.contains("reasoning_strength") {
        return None;
    }
    // Hugging Face's {% generation %} ... {% endgeneration %} only marks the reply's text for training: renderers
    // (llama.cpp's among them) leave the tags out and keep what is between them.
    let template = regex::Regex::new(r"\{%-?\s*(end)?generation\s*-?%\}").ok()?.replace_all(template, "").into_owned();
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
    env.add_function("strftime_now", |_fmt: String| "1 January 2026".to_string());
    env.add_template_owned("chat", template.clone()).ok()?;
    let tmpl = env.get_template("chat").ok()?;
    // What llama.cpp renders to probe a template: one user message, a prompt for the reply, no tools.
    let render = |effort: Option<&str>, thinking: bool| -> Option<String> {
        let messages = vec![context! { role => "user", content => "User message" }];
        let ctx = match effort {
            Some(e) => context! { messages, tools => Vec::<Value>::new(), bos_token => "", eos_token => "", add_generation_prompt => true,
                enable_thinking => thinking, reasoning_effort => e, reasoning_strength => e },
            None => context! { messages, tools => Vec::<Value>::new(), bos_token => "", eos_token => "", add_generation_prompt => true,
                enable_thinking => thinking },
        };
        tmpl.render(ctx).ok()
    };
    let unknown_on = render(Some(UNKNOWN), true);
    let unknown_off = render(Some(UNKNOWN), false);
    let default_render = render(None, true);
    let mut values: Vec<String> = Vec::new();
    let mut renders: Vec<String> = Vec::new();
    let mut default = None;
    for name in names(&template) {
        // Taken with thinking on, or (a level that turns it off) only with thinking off; either way not what an
        // unknown name gives.
        let taken = match render(Some(&name), true) {
            Some(r) if Some(&r) != unknown_on.as_ref() => Some(r),
            _ => render(Some(&name), false).filter(|r| Some(r) != unknown_off.as_ref() && render(Some(&name), true).is_none()),
        };
        let Some(r) = taken else { continue };
        // Two names that render the same are one level: the first the template names stands for both.
        if renders.contains(&r) {
            continue;
        }
        if default.is_none() && Some(&r) == default_render.as_ref() {
            default = Some(name.clone());
        }
        renders.push(r);
        values.push(name);
    }
    (!values.is_empty()).then_some(Thinking { values, default })
}

/// The short names a template spells out in quotes, in order, once each: where its levels are named.
fn names(template: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if q == b'\'' || q == b'"' {
            if let Some(len) = template[i + 1..].find(q as char) {
                let s = &template[i + 1..i + 1 + len];
                let level_like = !s.is_empty() && s.len() <= 16 && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
                if level_like && !out.iter().any(|o| o == s) {
                    out.push(s.to_string());
                }
                i += len + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // As Qwen4's template does it: a list it checks, "off" only with thinking off, high unasked.
    const QWEN4_LIKE: &str = r#"{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- for m in messages -%}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is false -%}
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('Conflicting thinking settings.') -}}{%- endif -%}
<think></think>
{%- else -%}
{%- if reasoning_effort == 'off' -%}{{- raise_exception('Conflicting thinking settings.') -}}{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
<think effort="{{ effort }}">
{%- endif -%}
{%- endif -%}"#;

    #[test]
    fn finds_the_levels_a_template_lists_with_its_default_and_the_one_that_turns_thinking_off() {
        let t = of_template(QWEN4_LIKE).unwrap();
        assert_eq!(t.values, ["xhigh", "high", "low", "off"]);
        assert_eq!(t.default.as_deref(), Some("high"));
    }

    #[test]
    fn a_template_that_takes_any_name_has_only_the_levels_that_change_what_it_renders() {
        let t = "{%- for m in messages %}{{ m.content }}{% endfor %}{%- if reasoning_effort == 'max' %} deep{% elif reasoning_effort == 'min' %} quick{% endif %} 'user' 'assistant'";
        let found = of_template(t).unwrap();
        assert_eq!(found.values, ["max", "min"]);
        assert_eq!(found.default, None);
    }

    #[test]
    fn no_levels_without_a_reasoning_effort_in_the_template() {
        assert_eq!(of_template("{% for m in messages %}{{ m.content }}{% endfor %}"), None);
        assert_eq!(of_template("{{ reasoning_effort }} {% raise %}"), None); // a template that doesn't even parse
    }

    #[test]
    fn names_are_quoted_short_words_in_order_once_each() {
        assert_eq!(names(r#"('xhigh', 'high') "low" 'high' 'Not a level' "<|im_start|>""#), ["xhigh", "high", "low"]);
    }
}
