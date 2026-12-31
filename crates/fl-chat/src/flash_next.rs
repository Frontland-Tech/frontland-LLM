//! Qwen3.8-Flash-Next's format. It follows the chat template in the model's file, with three differences: a marker
//! written in a message stays text, tool results take the order of their calls, and instructions given in the middle
//! of a conversation, which the template refuses, become a turn of the user.

use crate::{Effort, Message, Prompt, Role, Segments, Tool, Turn, dumps, in_call_order, is_space, trim_parts};

pub fn turns(prompt: &Prompt) -> Vec<Turn> {
    let messages = in_call_order(&prompt.messages);
    let opening = messages.iter().take_while(|m| m.role == Role::System).count();
    let (instructions, messages) = messages.split_at(opening);
    let mut turns = Vec::new();
    if let Some(turn) = first_turn(prompt, instructions) {
        turns.push((Some(Role::System), turn.0));
    }

    for (i, m) in messages.iter().enumerate() {
        let mut s = Segments::default();
        match m.role {
            Role::System | Role::User => {
                s.markers("<|im_start|>user\n");
                trim_parts(&m.content).into_iter().for_each(|part| s.text(part));
                s.markers("<|im_end|>\n");
            }
            Role::Tool => {
                // The results of one turn are together in one turn of the user.
                let is_tool = |m: Option<&&Message>| m.is_some_and(|m| m.role == Role::Tool);
                if i == 0 || !is_tool(messages.get(i - 1)) {
                    s.markers("<|im_start|>user");
                }
                s.markers("\n<tool_response>\n");
                trim_parts(&m.content).into_iter().for_each(|part| s.text(part));
                s.markers("\n</tool_response>");
                if !is_tool(messages.get(i + 1)) {
                    s.markers("<|im_end|>\n");
                }
            }
            Role::Assistant => {
                assistant(&mut s, m);
                if prompt.continue_last && i + 1 == messages.len() {
                    turns.push((None, s.0));
                    return turns;
                }
                s.markers("<|im_end|>\n");
            }
        }
        turns.push((Some(m.role), s.0));
    }

    let mut s = Segments::default();
    s.markers("<|im_start|>assistant\n<think>\n");
    if prompt.effort == Effort::Off {
        s.markers("\n</think>\n\n");
    }
    turns.push((None, s.0));
    turns
}

/// How much to think, the tools and the instructions, if there are any.
fn first_turn(prompt: &Prompt, instructions: &[&Message]) -> Option<Segments> {
    let mut parts = Vec::new();
    if let Some(text) = effort(prompt.effort) {
        let mut s = Segments::default();
        s.markers(text);
        parts.push(s);
    }
    if !prompt.tools.is_empty() {
        let mut s = Segments::default();
        tools(&mut s, &prompt.tools);
        parts.push(s);
    }
    let mut all = Segments::default();
    for m in instructions {
        let text = trim_parts(&m.content);
        if text.iter().any(|t| !t.is_empty()) {
            if !all.0.is_empty() {
                all.markers("\n");
            }
            text.into_iter().for_each(|part| all.text(part));
        }
    }
    if !all.0.is_empty() {
        parts.push(all);
    }

    if parts.is_empty() {
        return None;
    }
    let mut s = Segments::default();
    for (i, part) in parts.into_iter().enumerate() {
        s.markers(if i == 0 { "<|im_start|>system\n" } else { "\n\n" });
        s.0.extend(part.0);
    }
    s.markers("<|im_end|>\n");
    Some(s)
}

fn effort(effort: Effort) -> Option<&'static str> {
    match effort {
        Effort::Off | Effort::Medium => None,
        Effort::Low => Some(
            "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion \
             without unnecessary elaboration.",
        ),
        Effort::High | Effort::XHigh => Some(
            "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, \
             consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
        ),
    }
}

fn tools(s: &mut Segments, tools: &[Tool]) {
    s.markers("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.markers("\n");
        s.text(dumps(&t.definition));
    }
    s.markers(
        "\n</tools>\n\n\
         If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
         <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
         </parameter>\n</function>\n</tool_call>\n\n\
         <IMPORTANT>\nReminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested \
         within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, \
         but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do \
         not tell the user about function calls\n\
         </IMPORTANT>",
    );
}

/// All but the end of the turn.
fn assistant(s: &mut Segments, m: &Message) {
    s.markers("<|im_start|>assistant\n<think>\n");
    s.text(m.reasoning.trim_matches(is_space));
    s.markers("\n</think>\n\n");
    let content = trim_parts(&m.content);
    let mut separator = if content.iter().all(|part| part.is_empty()) { "" } else { "\n\n" };
    content.into_iter().for_each(|part| s.text(part));
    for call in &m.calls {
        s.markers(separator);
        s.markers("<tool_call>\n");
        s.call(call);
        s.markers("</tool_call>");
        separator = "\n";
    }
}
