//! Zero-dependency LaTeX-math to Unicode translator for the terminal Markdown renderer.
//!
//! Translates the LaTeX subset LLMs actually emit into styled one-dimensional Unicode text
//! (`\frac{a+b}{2}` -> `(a+b)/2`, `x_{i+1}^2` -> `xᵢ₊₁²`). Never fails: malformed or unknown
//! input degrades to readable literal text, and nesting is capped so it cannot overflow the
//! stack.

use ratatui::style::{Modifier, Style};
use ratatui::text::Span;

/// Cap on nested groups and arguments; deeper input is emitted literally.
const MAX_DEPTH: usize = 32;

type Cell = (char, Style);

/// Translate a LaTeX math expression (without delimiters) into styled spans. `\\` line breaks
/// become `'\n'` characters inside the spans.
pub fn render_math_spans(expr: &str, base: Style) -> Vec<Span<'static>> {
    let mut parser = Parser {
        src: expr.trim().chars().collect(),
        pos: 0,
        depth: 0,
        envs: Vec::new(),
    };
    let mut out = Out::default();
    parser.seq(&mut out, base, false, None);
    out.trim_end();

    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut text = String::new();
    let mut style = base;
    for (c, st) in out.cells {
        if st != style && !text.is_empty() {
            spans.push(Span::styled(std::mem::take(&mut text), style));
        }
        style = st;
        text.push(c);
    }
    if !text.is_empty() {
        spans.push(Span::styled(text, style));
    }
    spans
}

/// Whether a rendered math line may wrap between `a` and `b`: at spaces, after operators,
/// commas and brackets, but never before a closer, script, or combining mark.
pub(super) fn is_math_break(_prev: Option<char>, a: char, b: char) -> bool {
    if matches!(b, ' ' | ')' | ']' | '}' | ',' | '.' | ';' | ':' | '/' | '^' | '_' | '′' | '!')
        || is_combining(b)
        || is_script_glyph(b)
    {
        return false;
    }
    matches!(
        a,
        ' ' | '=' | '+' | '-' | '<' | '>' | '/' | ',' | '(' | ')' | '[' | ']'
    ) || is_spaced_operator(a)
        || super::markdown::is_cjk_breakable(a)
        || super::markdown::is_cjk_breakable(b)
}

fn is_combining(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x20D0..=0x20FF)
}

fn is_script_glyph(c: char) -> bool {
    matches!(c, '²' | '³' | '¹' | 'ⱼ' | 'ⱽ' | 'ʰ' | 'ʲ' | 'ʳ' | 'ʷ' | 'ʸ' | 'ˡ' | 'ˢ' | 'ˣ')
        || matches!(c as u32, 0x2070..=0x209C | 0x1D2C..=0x1D6A | 0x1D9C..=0x1DBF)
}

/// Binary operators and relations that read best with symmetric spacing.
fn is_spaced_operator(c: char) -> bool {
    "×·⊙⊗⊕∘±∓÷⋆∗≤≥≠≈≡∼≃≅∝≪≫∈∉∋⊂⊆⊃⊇∪∩∖∧∨→←↔⇒⇐⇔↦⊥∥≜≺≻⊢⊨".contains(c)
}

/// Styled output buffer.
#[derive(Default)]
struct Out {
    cells: Vec<Cell>,
    /// The last item needs a separating space before a following letter or digit
    /// (`\sin\theta` -> `sin θ`, `\frac{1}{2}m` -> `1/2 m`).
    glue: bool,
}

impl Out {
    fn last(&self) -> Option<char> {
        self.cells.last().map(|c| c.0)
    }

    fn push(&mut self, c: char, style: Style) {
        if std::mem::take(&mut self.glue) && c.is_alphanumeric() {
            self.cells.push((' ', style));
        }
        self.cells.push((c, style));
    }

    fn push_str(&mut self, s: &str, style: Style) {
        for c in s.chars() {
            self.push(c, style);
        }
    }

    /// Append already rendered cells without consuming `glue`.
    fn extend_raw(&mut self, cells: impl IntoIterator<Item = Cell>) {
        self.cells.extend(cells);
    }

    /// Collapsing space: ignored after another space or at a line start.
    fn space(&mut self, style: Style) {
        self.glue = false;
        if !matches!(self.last(), None | Some(' ' | '\n')) {
            self.cells.push((' ', style));
        }
    }

    /// Exactly `n` spaces, absorbing any already pending.
    fn wide_space(&mut self, n: usize, style: Style) {
        self.glue = false;
        self.trim_spaces();
        self.extend_raw(std::iter::repeat_n((' ', style), n));
    }

    /// Separate a following multi-char item from a preceding operand.
    fn separate(&mut self, style: Style) {
        self.glue = false;
        if self
            .last()
            .is_some_and(|c| c.is_alphanumeric() || is_combining(c) || matches!(c, ')' | ']'))
        {
            self.cells.push((' ', style));
        }
    }

    fn newline(&mut self, style: Style) {
        self.glue = false;
        self.trim_spaces();
        if !matches!(self.last(), None | Some('\n')) {
            self.cells.push(('\n', style));
        }
    }

    fn trim_spaces(&mut self) {
        while self.last() == Some(' ') {
            self.cells.pop();
        }
    }

    fn trim_end(&mut self) {
        while matches!(self.last(), Some(' ' | '\n')) {
            self.cells.pop();
        }
    }
}

struct Env {
    /// Columns are data (matrix, cases) rather than alignment points.
    tabular: bool,
    close: &'static str,
}

struct Parser {
    src: Vec<char>,
    pos: usize,
    depth: usize,
    envs: Vec<Env>,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        let hit = self.peek() == Some(c);
        self.pos += usize::from(hit);
        hit
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.pos += 1;
        }
    }

    /// Parse until `stop` (left unconsumed) or end of input.
    fn seq(&mut self, out: &mut Out, style: Style, text: bool, stop: Option<char>) {
        while let Some(c) = self.peek() {
            if stop == Some(c) {
                return;
            }
            self.atom(out, style, text);
        }
    }

    fn atom(&mut self, out: &mut Out, style: Style, text: bool) {
        let Some(c) = self.peek() else { return };
        self.pos += 1;
        match c {
            '{' => self.group(out, style, text),
            '\\' => self.command(out, style, text),
            '^' | '_' if !text => self.script(out, style, c),
            '&' => {
                let tabular = self.envs.last().is_some_and(|e| e.tabular);
                if tabular && !matches!(out.last(), None | Some('\n')) {
                    out.wide_space(2, style);
                } else {
                    out.space(style);
                }
            }
            '\'' if !text => out.extend_raw([('′', style)]),
            '$' if text => {}
            '~' => out.space(style),
            c if c.is_whitespace() => {
                if text && out.cells.is_empty() {
                    // A leading space inside `\text{ N}` is intentional.
                    out.cells.push((' ', style));
                } else {
                    out.space(style);
                }
            }
            c => out.push(c, style),
        }
    }

    /// Body of a `{...}` group whose opening brace is already consumed.
    fn group(&mut self, out: &mut Out, style: Style, text: bool) {
        if self.depth >= MAX_DEPTH {
            let raw = self.raw_until_close();
            out.push_str(&raw, style);
            return;
        }
        self.depth += 1;
        self.seq(out, style, text, Some('}'));
        self.eat('}');
        self.depth -= 1;
    }

    /// Raw source up to the matching `}` (consumed), starting inside the group.
    fn raw_until_close(&mut self) -> String {
        let mut nest = 0usize;
        let mut raw = String::new();
        while let Some(c) = self.peek() {
            self.pos += 1;
            match c {
                '{' => nest += 1,
                '}' if nest == 0 => break,
                '}' => nest -= 1,
                '\\' => {
                    raw.push(c);
                    if let Some(next) = self.peek() {
                        self.pos += 1;
                        raw.push(next);
                    }
                    continue;
                }
                _ => {}
            }
            raw.push(c);
        }
        raw
    }

    /// Raw content of a following `{...}`, if there is one.
    fn raw_group(&mut self) -> Option<String> {
        let save = self.pos;
        self.skip_ws();
        if self.eat('{') {
            return Some(self.raw_until_close());
        }
        self.pos = save;
        None
    }

    /// One command argument: a braced group or a single token.
    fn arg(&mut self, out: &mut Out, style: Style, text: bool) {
        self.skip_ws();
        match self.peek() {
            None | Some('}' | '&') => {}
            Some('{') => {
                self.pos += 1;
                self.group(out, style, text);
            }
            Some(c) if self.depth >= MAX_DEPTH => {
                self.pos += 1;
                out.push(c, style);
            }
            Some(_) => {
                self.depth += 1;
                self.atom(out, style, text);
                self.depth -= 1;
            }
        }
    }

    /// Render one argument separately: trimmed and on a single line.
    fn sub(&mut self, style: Style) -> Vec<Cell> {
        let mut out = Out::default();
        self.arg(&mut out, style, false);
        single_line(out)
    }

    fn script(&mut self, out: &mut Out, style: Style, mark: char) {
        if matches!(self.peek(), None | Some('}' | '&')) {
            out.push(mark, style);
            return;
        }
        let cells = self.sub(style);
        push_script(out, cells, style, mark);
    }

    fn command(&mut self, out: &mut Out, style: Style, text: bool) {
        let Some(first) = self.peek() else {
            out.push('\\', style);
            return;
        };
        if !first.is_ascii_alphabetic() {
            self.pos += 1;
            match first {
                '\\' => {
                    self.eat('*');
                    self.skip_row_gap();
                    out.newline(style);
                }
                ',' | ':' | ';' | '>' | '/' => out.space(style),
                '!' => {}
                '|' => out.push('‖', style),
                '%' | '$' | '_' | '&' | '#' | '{' | '}' => out.push(first, style),
                c if c.is_whitespace() => out.space(style),
                c => {
                    out.push('\\', style);
                    out.push(c, style);
                }
            }
            return;
        }

        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
            self.pos += 1;
        }
        let name: String = self.src[start..self.pos].iter().collect();
        match name.as_str() {
            "left" | "right" | "middle" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr"
            | "Bigl" | "Bigr" | "biggl" | "biggr" | "Biggl" | "Biggr" | "bigm" | "Bigm" => {
                self.skip_ws();
                match self.peek() {
                    Some('.') => self.pos += 1,
                    Some('<') => {
                        self.pos += 1;
                        out.push('⟨', style);
                    }
                    Some('>') => {
                        self.pos += 1;
                        out.push('⟩', style);
                    }
                    _ => {}
                }
            }
            "displaystyle" | "textstyle" | "scriptstyle" | "scriptscriptstyle" | "limits"
            | "nolimits" | "hline" | "nonumber" | "notag" | "rm" | "bf" | "it" | "centering" => {
                self.skip_ws()
            }

            "text" | "textrm" | "textsf" | "texttt" | "textnormal" | "mbox" => {
                self.arg(out, style, true)
            }
            "mathrm" | "mathsf" | "mathtt" | "mathcal" | "mathscr" | "mathfrak" | "mathnormal"
            | "underbrace" | "overbrace" => self.arg(out, style, text),
            "operatorname" => {
                self.eat('*');
                out.separate(style);
                self.arg(out, style, true);
                out.glue = true;
            }
            "mathbf" | "boldsymbol" | "bm" | "boxed" | "pmb" => {
                self.arg(out, style.add_modifier(Modifier::BOLD), text)
            }
            "textbf" => self.arg(out, style.add_modifier(Modifier::BOLD), true),
            "mathit" => self.arg(out, style.add_modifier(Modifier::ITALIC), text),
            "textit" | "emph" => self.arg(out, style.add_modifier(Modifier::ITALIC), true),
            "mathbb" => {
                for (c, st) in self.sub(style.add_modifier(Modifier::BOLD)) {
                    out.push(blackboard(c), st);
                }
            }

            "quad" => out.wide_space(2, style),
            "qquad" => out.wide_space(4, style),
            "enspace" | "thinspace" | "space" => out.space(style),
            "hspace" | "vspace" => {
                self.eat('*');
                self.raw_group();
                out.space(style);
            }
            "newline" => out.newline(style),
            "label" | "phantom" | "color" => {
                self.raw_group();
            }
            "textcolor" => {
                self.raw_group();
                self.arg(out, style, text);
            }
            "tag" => {
                self.eat('*');
                out.wide_space(2, style);
                out.push('(', style);
                self.arg(out, style, true);
                out.push(')', style);
            }

            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let num = self.sub(style);
                let den = self.sub(style);
                out.separate(style);
                push_wrapped(out, num, style, is_simple_numerator);
                out.push('/', style);
                push_wrapped(out, den, style, is_simple_denominator);
                out.glue = true;
            }
            "binom" | "dbinom" | "tbinom" => {
                let n = self.sub(style);
                let k = self.sub(style);
                out.separate(style);
                out.push_str("C(", style);
                out.extend_raw(n);
                out.push_str(", ", style);
                out.extend_raw(k);
                out.push(')', style);
            }
            "sqrt" => {
                if self.peek() == Some('[') && self.depth < MAX_DEPTH {
                    self.pos += 1;
                    self.depth += 1;
                    let mut idx = Out::default();
                    self.seq(&mut idx, style, false, Some(']'));
                    self.eat(']');
                    self.depth -= 1;
                    let idx = single_line(idx);
                    out.separate(style);
                    match to_script(&idx, true) {
                        Some(s) => out.push_str(&s, style),
                        None => out.extend_raw(idx),
                    }
                }
                let body = self.sub(style);
                out.push('√', style);
                push_wrapped(out, body, style, |s| {
                    s.len() == 1 || s.iter().all(char::is_ascii_digit)
                });
                out.glue = true;
            }
            "overset" | "stackrel" | "underset" => {
                let mark = if name == "underset" { '_' } else { '^' };
                let script = self.sub(style);
                self.arg(out, style, false);
                push_script(out, script, style, mark);
            }
            "xrightarrow" | "xleftarrow" => {
                let script = self.sub(style);
                out.push(if name == "xrightarrow" { '→' } else { '←' }, style);
                push_script(out, script, style, '^');
            }
            "pmod" => {
                out.space(style);
                out.push_str("(mod ", style);
                self.arg(out, style, false);
                out.push(')', style);
            }
            "not" => {
                let mut cells = self.sub(style).into_iter();
                match cells.next() {
                    Some(('=', st)) => out.push('≠', st),
                    Some(('∈', st)) => out.push('∉', st),
                    Some((c, st)) => {
                        out.push(c, st);
                        out.push('\u{0338}', st);
                    }
                    None => out.push_str("\\not", style),
                }
                out.extend_raw(cells);
            }
            "begin" => self.begin_env(out, style),
            "end" => self.end_env(out, style),

            _ => {
                if let Some(mark) = accent(&name) {
                    self.accent(out, style, &name, mark);
                } else if let Some(sym) = symbol(&name) {
                    self.symbol(out, style, sym);
                } else if is_function(&name) {
                    out.separate(style);
                    out.push_str(if name == "bmod" { "mod" } else { &name }, style);
                    out.glue = true;
                } else {
                    out.push('\\', style);
                    out.push_str(&name, style);
                    // Keep `\foo{x}` readable once its braces are stripped.
                    out.glue = true;
                }
            }
        }
    }

    /// Skip the optional `[4pt]` gap after `\\`, leaving a genuine bracketed expression alone.
    fn skip_row_gap(&mut self) {
        if self.peek() != Some('[') {
            return;
        }
        let Some(len) = self.src[self.pos..].iter().position(|&c| c == ']') else {
            return;
        };
        let body: String = self.src[self.pos + 1..self.pos + len].iter().collect();
        let body = body.trim();
        let is_length = ["pt", "em", "ex", "mm", "cm", "in"].iter().any(|unit| {
            body.strip_suffix(unit)
                .is_some_and(|n| n.trim().parse::<f32>().is_ok())
        });
        if is_length {
            self.pos += len + 1;
        }
    }

    fn accent(&mut self, out: &mut Out, style: Style, name: &str, mark: char) {
        let cells = self.sub(style);
        if cells.is_empty() {
            return;
        }
        if cells.iter().filter(|c| !is_combining(c.0)).count() == 1 {
            for (c, st) in cells {
                out.push(c, st);
            }
            out.push(mark, style);
            return;
        }
        let label = match name {
            "overline" => "bar",
            "widehat" => "hat",
            "widetilde" => "tilde",
            "overrightarrow" => "vec",
            other => other,
        };
        out.separate(style);
        out.push_str(label, style);
        out.push('(', style);
        out.extend_raw(cells);
        out.push(')', style);
    }

    fn symbol(&mut self, out: &mut Out, style: Style, sym: &str) {
        let op = sym.chars().next().unwrap_or(' ');
        if is_spaced_operator(op) {
            // LaTeX needs a space to end a command name (`a\times b`), so mirror whichever
            // side has one to keep the operator symmetric.
            let next = self.peek();
            let spaced = out.last() == Some(' ') || next.is_some_and(char::is_whitespace);
            if spaced && !matches!(out.last(), Some('(' | '[' | '{' | '|')) {
                out.space(style);
            }
            out.push_str(sym, style);
            let tight = matches!(
                next,
                None | Some(')' | ']' | '}' | ',' | '^' | '_' | '&' | '.' | ';')
            );
            if spaced && !tight {
                out.space(style);
            }
            return;
        }
        out.push_str(sym, style);
        match op {
            // Prefix operators hug their operand: `\partial x` -> `∂x`.
            '∂' | '∇' | 'Δ' | '∀' | '∃' | '¬' => {
                let save = self.pos;
                self.skip_ws();
                if !self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    self.pos = save;
                }
            }
            '∑' | '∏' | '∫' | '∬' | '∭' | '∮' => out.glue = true,
            _ => {}
        }
    }

    fn begin_env(&mut self, out: &mut Out, style: Style) {
        let Some(raw) = self.raw_group() else {
            out.push_str("\\begin", style);
            return;
        };
        let name = raw.trim().trim_end_matches('*');
        if matches!(name, "array" | "tabular") && self.peek() == Some('[') {
            while self.peek().is_some_and(|c| c != ']') {
                self.pos += 1;
            }
            self.eat(']');
        }
        if matches!(name, "array" | "tabular" | "alignat" | "alignedat") {
            self.raw_group();
        }
        let (tabular, open, close) = match name {
            "pmatrix" => (true, "(", ")"),
            "bmatrix" => (true, "[", "]"),
            "Bmatrix" => (true, "{", "}"),
            "vmatrix" => (true, "|", "|"),
            "Vmatrix" => (true, "‖", "‖"),
            "cases" | "dcases" => (true, "{ ", ""),
            "matrix" | "smallmatrix" | "array" | "tabular" => (true, "", ""),
            _ => (false, "", ""),
        };
        out.push_str(open, style);
        self.skip_ws();
        self.envs.push(Env { tabular, close });
    }

    fn end_env(&mut self, out: &mut Out, style: Style) {
        if self.raw_group().is_none() {
            out.push_str("\\end", style);
            return;
        }
        if let Some(env) = self.envs.pop() {
            out.trim_end();
            out.push_str(env.close, style);
        }
    }
}

/// Trim rendered output and fold its line breaks, for use inside a fraction, script, etc.
fn single_line(mut out: Out) -> Vec<Cell> {
    out.trim_end();
    out.cells
        .into_iter()
        .skip_while(|c| c.0 == ' ')
        .map(|(c, st)| (if c == '\n' { ' ' } else { c }, st))
        .collect()
}

/// Push `cells`, parenthesized unless `simple` accepts them.
fn push_wrapped(out: &mut Out, cells: Vec<Cell>, style: Style, simple: fn(&[char]) -> bool) {
    let chars: Vec<char> = cells.iter().map(|c| c.0).collect();
    if simple(&chars) {
        out.extend_raw(cells);
    } else {
        out.push('(', style);
        out.extend_raw(cells);
        out.push(')', style);
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || is_combining(c) || is_script_glyph(c) || matches!(c, '.' | '_' | '∂' | '∞')
}

fn is_simple_numerator(s: &[char]) -> bool {
    !s.is_empty() && s.iter().all(|&c| is_word_char(c))
}

/// Stricter than the numerator: `1/2m` would read as `(1/2)m`, so only a number, a single
/// (possibly subscripted) symbol, or a differential such as `dx` / `∂x` stays bare.
fn is_simple_denominator(s: &[char]) -> bool {
    if !is_simple_numerator(s) {
        return false;
    }
    if s.iter().all(|&c| c.is_ascii_digit() || c == '.') {
        return true;
    }
    let s = match s {
        ['d' | '∂', rest @ ..] if rest.first().is_some_and(|c| c.is_alphabetic()) => rest,
        s => s,
    };
    let is_suffix = |c: char| is_combining(c) || is_script_glyph(c);
    match s {
        [first, rest @ ..] if !first.is_ascii_digit() => {
            rest.iter().all(|&c| is_suffix(c))
                || rest
                    .iter()
                    .position(|&c| !is_suffix(c))
                    .is_some_and(|k| rest[k] == '_')
        }
        _ => false,
    }
}

/// Emit a script as Unicode glyphs when every char has one, else as `_word` / `^(expr)`.
fn push_script(out: &mut Out, cells: Vec<Cell>, style: Style, mark: char) {
    if cells.is_empty() {
        return;
    }
    if out.cells.len() > 1 {
        out.trim_spaces();
    }
    let sup = mark == '^';
    if let Some(s) = to_script(&cells, sup) {
        let st = cells[0].1;
        // Keeps any pending glue so `\sin^2\theta` still separates `θ`.
        out.extend_raw(s.chars().map(|c| (c, st)));
        return;
    }
    let chars: Vec<char> = cells.iter().map(|c| c.0).collect();
    let bare = chars.iter().filter(|&&c| !is_combining(c)).count() == 1
        || (!sup && chars.iter().all(|&c| c.is_alphanumeric()))
        || is_parenthesized(&chars);
    out.extend_raw([(mark, style)]);
    if bare {
        out.extend_raw(cells);
    } else {
        out.extend_raw([('(', style)]);
        out.extend_raw(cells);
        out.extend_raw([(')', style)]);
    }
    out.glue = true;
}

/// Whether one matching pair of parentheses encloses all of `s`.
fn is_parenthesized(s: &[char]) -> bool {
    let mut nest = 0i32;
    for (i, c) in s.iter().enumerate() {
        match c {
            '(' => nest += 1,
            ')' => nest -= 1,
            _ => {}
        }
        if nest <= 0 {
            return i > 0 && i + 1 == s.len() && *c == ')';
        }
    }
    false
}

/// All-or-nothing conversion to superscript / subscript glyphs.
fn to_script(cells: &[Cell], sup: bool) -> Option<String> {
    let at = |i: Option<usize>| i.and_then(|i| cells.get(i)).map(|c| c.0);
    let mut s = String::new();
    for (i, &(c, _)) in cells.iter().enumerate() {
        let (prev, next) = (at(i.checked_sub(1)), at(Some(i + 1)));
        let both = |f: fn(char) -> bool| prev.is_some_and(f) && next.is_some_and(f);
        match c {
            // Dropping the space would fuse two words.
            ' ' if both(char::is_alphanumeric) => return None,
            ' ' => {}
            ':' if both(|c| c.is_ascii_digit()) => s.push(':'),
            c => s.push(if sup { superscript(c)? } else { subscript(c)? }),
        }
    }
    (!s.is_empty()).then_some(s)
}

/// Look `c` up in `from` and return the char at the same position in `to`.
fn translate(c: char, from: &str, to: &str) -> Option<char> {
    from.chars().position(|f| f == c).and_then(|i| to.chars().nth(i))
}

fn superscript(c: char) -> Option<char> {
    translate(
        c,
        "0123456789+-−=()abcdefghijklmnoprstuvwxyzABDEGHIJKLMNOPRTUVWβγδθφϕχ∘°⊤′*∗†",
        "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂᵝᵞᵟᶿᵠᵠᵡ°°ᵀ′*∗†",
    )
}

fn subscript(c: char) -> Option<char> {
    translate(
        c,
        "0123456789+-−=()aehijklmnoprstuvxβγρφϕχ",
        "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵩᵪ",
    )
}

fn blackboard(c: char) -> char {
    translate(c, "RNZQCEPHF1", "ℝℕℤℚℂ𝔼ℙℍ𝔽𝟙").unwrap_or(c)
}

/// Combining mark for an accent command.
fn accent(name: &str) -> Option<char> {
    Some(match name {
        "hat" | "widehat" => '\u{0302}',
        "bar" | "overline" => '\u{0304}',
        "vec" | "overrightarrow" => '\u{20D7}',
        "tilde" | "widetilde" => '\u{0303}',
        "dot" => '\u{0307}',
        "ddot" => '\u{0308}',
        "underline" => '\u{0332}',
        _ => return None,
    })
}

fn is_function(name: &str) -> bool {
    matches!(
        name,
        "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "arcsin" | "arccos" | "arctan" | "sinh"
            | "cosh" | "tanh" | "coth" | "log" | "ln" | "lg" | "exp" | "lim" | "liminf" | "limsup"
            | "max" | "min" | "sup" | "inf" | "arg" | "argmax" | "argmin" | "det" | "dim" | "ker"
            | "gcd" | "hom" | "Pr" | "mod" | "bmod"
    )
}

fn symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        // Greek
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" => "ϵ",
        "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" => "ϕ",
        "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        // Binary operators
        "times" => "×",
        "cdot" | "cdotp" => "·",
        "odot" => "⊙",
        "otimes" => "⊗",
        "oplus" => "⊕",
        "circ" => "∘",
        "bullet" => "•",
        "pm" => "±",
        "mp" => "∓",
        "div" => "÷",
        "star" => "⋆",
        "ast" => "∗",
        "cup" => "∪",
        "cap" => "∩",
        "setminus" => "∖",
        "land" | "wedge" => "∧",
        "lor" | "vee" => "∨",
        // Relations
        "lt" => "<",
        "gt" => ">",
        "le" | "leq" | "leqslant" => "≤",
        "ge" | "geq" | "geqslant" => "≥",
        "ne" | "neq" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "cong" => "≅",
        "propto" => "∝",
        "triangleq" => "≜",
        "coloneqq" => "≔",
        "ll" => "≪",
        "gg" => "≫",
        "prec" => "≺",
        "succ" => "≻",
        "in" => "∈",
        "notin" => "∉",
        "ni" => "∋",
        "subset" => "⊂",
        "subseteq" => "⊆",
        "supset" => "⊃",
        "supseteq" => "⊇",
        "perp" => "⊥",
        "parallel" => "∥",
        "mid" | "vert" | "lvert" | "rvert" => "|",
        "Vert" | "lVert" | "rVert" => "‖",
        "vdash" => "⊢",
        "models" => "⊨",
        // Logic and sets
        "emptyset" | "varnothing" => "∅",
        "forall" => "∀",
        "exists" => "∃",
        "nexists" => "∄",
        "neg" | "lnot" => "¬",
        "therefore" => "∴",
        "because" => "∵",
        "top" => "⊤",
        "bot" => "⊥",
        // Arrows
        "to" | "rightarrow" | "longrightarrow" => "→",
        "gets" | "leftarrow" | "longleftarrow" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" | "Longrightarrow" | "implies" => "⇒",
        "Leftarrow" | "Longleftarrow" | "impliedby" => "⇐",
        "Leftrightarrow" | "Longleftrightarrow" | "iff" => "⇔",
        "mapsto" => "↦",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "rightleftharpoons" => "⇌",
        // Big operators and calculus
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "iint" => "∬",
        "iiint" => "∭",
        "oint" => "∮",
        "bigcup" => "⋃",
        "bigcap" => "⋂",
        "bigoplus" => "⨁",
        "bigotimes" => "⨂",
        "partial" => "∂",
        "nabla" => "∇",
        "infty" => "∞",
        // Delimiters
        "langle" => "⟨",
        "rangle" => "⟩",
        "lfloor" => "⌊",
        "rfloor" => "⌋",
        "lceil" => "⌈",
        "rceil" => "⌉",
        "lbrace" => "{",
        "rbrace" => "}",
        "lbrack" => "[",
        "rbrack" => "]",
        "backslash" => "\\",
        "colon" => ":",
        // Miscellaneous
        "degree" | "deg" => "°",
        "angle" => "∠",
        "triangle" => "△",
        "square" | "Box" => "□",
        "blacksquare" | "qed" => "∎",
        "checkmark" => "✓",
        "dots" | "ldots" | "dotsc" => "…",
        "cdots" | "dotsb" => "⋯",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "Re" => "ℜ",
        "Im" => "ℑ",
        "aleph" => "ℵ",
        "prime" => "′",
        "dagger" => "†",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(expr: &str) -> String {
        render_math_spans(expr, Style::default())
            .iter()
            .map(|s| s.content.as_ref())
            .collect()
    }

    fn check(cases: &[(&str, &str)]) {
        for (src, want) in cases {
            assert_eq!(plain(src), *want, "source: {src}");
        }
    }

    const SCREENSHOT: &str = r"I_{\text{jpeg}} = \text{JPEG}_{4:2:0}\Big(\text{sRGB}\big(\text{Clip}\big(\mathbf{M}_{\text{CCM}}[\mathbf{A} + \mathbf{D}(y) \odot S(x,y)]\big)\big)\Big)";

    #[test]
    fn screenshot_formula_renders_cleanly_with_bold_matrices() {
        assert_eq!(
            plain(SCREENSHOT),
            "I_jpeg = JPEG₄:₂:₀(sRGB(Clip(M_CCM[A + D(y) ⊙ S(x,y)])))"
        );
        let bold: Vec<String> = render_math_spans(SCREENSHOT, Style::default())
            .into_iter()
            .filter(|s| s.style.add_modifier.contains(Modifier::BOLD))
            .map(|s| s.content.into_owned())
            .collect();
        assert_eq!(bold, ["M", "A", "D"]);
    }

    #[test]
    fn text_units_and_spacing() {
        check(&[
            (r"V/R", "V/R"),
            (r"\varepsilon", "ε"),
            (r"R = 10 \text{ \Omega}", "R = 10 Ω"),
            (r"\text{ \Omega}", " Ω"),
            (r"\text{ N·s}", " N·s"),
            (r"4 \text{ 小時}", "4 小時"),
            (r"5\,\text{N}\cdotp\text{s}", "5 N·s"),
            (r"a\times b", "a × b"),
            (r"x \in\mathbb{R}", "x ∈ ℝ"),
            (r"f(x, \cdot)", "f(x, ·)"),
            (r"a \quad b\!c", "a  bc"),
            (r"\text{a_b}", "a_b"),
        ]);
    }

    #[test]
    fn fractions_roots_and_accents() {
        check(&[
            (r"\frac{1}{2}mv^2", "1/2 mv²"),
            (r"2\frac{1}{3}", "2 1/3"),
            (r"\frac{a+b}{c+d}", "(a+b)/(c+d)"),
            (r"\frac{1}{2m}", "1/(2m)"),
            (r"\frac12", "1/2"),
            (r"\dfrac{\partial f}{\partial x}", "∂f/∂x"),
            (r"\frac{V_{\text{out}}}{V_{\text{CC}}}", "Vₒᵤₜ/V_CC"),
            (r"\sqrt{x}", "√x"),
            (r"\sqrt{x+1}", "√(x+1)"),
            (r"\sqrt[3]{x}", "³√x"),
            (r"\hat{x}", "x\u{302}"),
            (r"\vec F", "F\u{20d7}"),
            (r"\overline{AB}", "bar(AB)"),
        ]);
    }

    #[test]
    fn scripts_convert_all_or_nothing() {
        check(&[
            (r"x_{i+1}^2", "xᵢ₊₁²"),
            (r"10^{-3}", "10⁻³"),
            (r"x^{aq}", "x^(aq)"),
            (r"e^{-x^2}", "e^(-x²)"),
            (r"I_{\text{jpeg}}x", "I_jpeg x"),
            (r"a_{i,j}", "a_(i,j)"),
            (r"\sum_{i=1}^{n} x_i", "∑ᵢ₌₁ⁿ xᵢ"),
            (r"\int_0^\infty f", "∫₀^∞ f"),
            (r"90^\circ", "90°"),
            (r"\sin^2\theta", "sin² θ"),
            (r"\lim_{x \to 0} f'(x)", "lim_(x → 0) f′(x)"),
            (r"x^{}", "x"),
        ]);
    }

    #[test]
    fn script_tables_are_aligned() {
        for (c, up) in [('z', 'ᶻ'), ('A', 'ᴬ'), ('W', 'ᵂ'), ('χ', 'ᵡ'), ('†', '†')] {
            assert_eq!(superscript(c), Some(up));
        }
        for (c, down) in [('a', 'ₐ'), ('x', 'ₓ'), ('χ', 'ᵪ')] {
            assert_eq!(subscript(c), Some(down));
        }
    }

    #[test]
    fn environments_and_delimiters() {
        check(&[
            (
                "\\begin{aligned}\n a &= b + c \\\\[4pt]\n   &= d\n\\end{aligned}",
                "a = b + c\n= d",
            ),
            (
                r"A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
                "A = [1  2\n3  4]",
            ),
            (
                r"\begin{cases} x & \text{if } x > 0 \\ 0 & \text{else} \end{cases}",
                "{ x  if x > 0\n0  else",
            ),
            (r"\left\{ x \right.", "{ x"),
            (r"\left\| v \right\|", "‖ v ‖"),
            (r"50\% \& \$5 \#1 a\_b", "50% & $5 #1 a_b"),
        ]);
    }

    #[test]
    fn malformed_input_never_panics_or_loses_text() {
        check(&[
            (r"\foo{x}", r"\foo x"),
            (r"I_{\text{jpeg", "I_jpeg"),
            (r"x^", "x^"),
            (r"x_", "x_"),
            ("a\\", "a\\"),
            (r"\frac{a}", "a/()"),
            (r"a } b", "a } b"),
            (r"\begin", r"\begin"),
            ("", ""),
        ]);
        // Every truncation of a formula is safe.
        for (i, _) in SCREENSHOT.char_indices() {
            plain(&SCREENSHOT[..i]);
        }
        for unit in ["{", "\\frac{", "x^", "\\hat", "\\sqrt[", "\\text{", "\\begin{a}", "\\left", "_{^{", "\\not"] {
            plain(&unit.repeat(20_000));
        }
        let deep = format!("{}x{}", "{".repeat(5000), "}".repeat(5000));
        assert!(plain(&deep).contains('x'));
    }
}
