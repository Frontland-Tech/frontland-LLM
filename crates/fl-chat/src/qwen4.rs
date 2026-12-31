//! Qwen4's format. It follows the model's official `encoding_qwen4.py`, down to which pieces are tokenized apart.

use crate::{Effort, Message, Prompt, Role, Segments, Tool, Turn, dumps, in_call_order, is_space, trim_parts};

pub fn turns(prompt: &Prompt) -> Vec<Turn> {
    let mut turns = Vec::new();
    // The effort is always said, so there is always a system turn first for the tools to join.
    let mut s = Segments::default();
    s.markers("<|im_start|>system\n");
    s.text(format!("Reasoning effort is set to {}.", effort(prompt.effort)));
    if !prompt.tools.is_empty() {
        s.markers("\n\n");
        tools(&mut s, &prompt.tools);
    }
    s.markers("<|im_end|>\n");
    turns.push((Some(Role::System), s.0));

    let messages = in_call_order(&prompt.messages);
    for (i, m) in messages.iter().enumerate() {
        let mut s = Segments::default();
        if prompt.continue_last && i + 1 == messages.len() && m.role == Role::Assistant {
            assistant(&mut s, m);
            turns.push((None, s.0));
            return turns;
        }
        match m.role {
            Role::System | Role::User => {
                let name = if m.role == Role::System { "system" } else { "user" };
                s.markers(format!("<|im_start|>{name}\n"));
                m.content.iter().for_each(|part| s.text(part));
                s.markers("<|im_end|>\n");
            }
            Role::Tool => {
                s.markers("<|im_start|>tool\n");
                m.content.iter().for_each(|part| s.text(part));
                s.markers("\n<|im_end|>\n");
            }
            Role::Assistant => {
                assistant(&mut s, m);
                s.markers("<|im_end|>");
                s.markers("\n");
            }
        }
        turns.push((Some(m.role), s.0));
    }

    let mut s = Segments::default();
    s.markers("<|im_start|>assistant\n");
    s.markers("<think>");
    if prompt.effort == Effort::Off {
        s.markers("</think>");
    }
    turns.push((None, s.0));
    turns
}

fn effort(effort: Effort) -> &'static str {
    match effort {
        Effort::Off => "off",
        Effort::Low => "low",
        Effort::Medium | Effort::High => "high",
        Effort::XHigh => "xhigh",
    }
}

fn tools(s: &mut Segments, tools: &[Tool]) {
    s.markers(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        s.text(dumps(&t.definition));
        s.markers("\n");
    }
    s.markers("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    s.markers("<tool_call>\n");
    s.text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    s.markers("</tool_call>");
}

/// All but the end of the turn.
fn assistant(s: &mut Segments, m: &Message) {
    s.markers("<|im_start|>assistant\n");
    s.markers("<think>");
    s.text(m.reasoning.trim_matches(is_space));
    s.markers("</think>");
    for part in trim_parts(&m.content) {
        s.text(part);
    }
    for call in &m.calls {
        s.markers("<tool_call>\n");
        s.call(call);
        s.markers("</tool_call>");
    }
}
