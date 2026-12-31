use std::sync::LazyLock;

use regex::Regex;

/// The model's rule (`pretokenize_regex` in its tokenizer_config.json) is
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
///
/// `regex` has no look-ahead, in exchange for linear time on any input. So the last two
/// alternatives are one `\s+` here, and `words` gives back the final space when a word follows.
static RULE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
        r"|\p{N}",
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        r"|\s*[\r\n]+",
        r"|(?<space>\s+)",
    ))
    .expect("the rule is valid")
});

/// Calls `f` with each piece of `text`, in order; the pieces cover all of it.
pub fn words<'t>(text: &'t str, mut f: impl FnMut(&'t str)) {
    let mut at = 0;
    while let Some(m) = RULE.find_at(text, at) {
        debug_assert_eq!(m.start(), at, "every character is matched");
        let mut end = m.end();
        // `\s+(?!\S)`: a run of spaces before a word leaves its last space to that word.
        let is_space_run = m.as_str().chars().all(char::is_whitespace) && !m.as_str().ends_with(['\r', '\n']);
        if is_space_run && end < text.len() {
            let last = m.as_str().chars().next_back().map_or(0, char::len_utf8);
            if last < m.len() {
                end -= last;
            }
        }
        f(&text[at..end]);
        at = end;
    }
}

#[cfg(test)]
mod tests {
    fn words(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        super::words(s, |w| out.push(w));
        assert_eq!(out.concat(), s);
        out
    }

    #[test]
    fn rule() {
        assert_eq!(words("Olá, mundo!"), ["Olá", ",", " mundo", "!"]);
        assert_eq!(words("I'LL it's"), ["I", "'LL", " it", "'s"]);
        assert_eq!(words("2026"), ["2", "0", "2", "6"]);
        assert_eq!(words("a   b"), ["a", "  ", " b"]);
        assert_eq!(words("a   "), ["a", "   "]);
        assert_eq!(words("a \n\n  b"), ["a", " \n\n", " ", " b"]);
        assert_eq!(words("  1"), [" ", " ", "1"]);
        assert_eq!(words("x();\n\ty"), ["x", "();\n", "\ty"]);
        assert_eq!(words(""), [""; 0]);
    }
}
