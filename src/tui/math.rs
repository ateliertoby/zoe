//! Zero-dependency LaTeX-math to Unicode translator for the terminal Markdown renderer.
//!
//! Translates the LaTeX subset LLMs actually emit into styled one-dimensional Unicode text
//! (`\frac{a+b}{2}` -> `(a+b)/2`, `x_{i+1}^2` -> `xᵢ₊₁²`). Never fails: malformed or unknown
//! input degrades to readable literal text, and nesting is capped so it cannot overflow the
//! stack.
//!
//! Display math additionally lays out matrices, fractions, operator limits, and aligned rows
//! in two dimensions ([`render_math_display`]). Both modes share one parser: a 2D construct
//! occupies a single placeholder cell in the output buffer until the buffer is laid out.

use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use unicode_width::UnicodeWidthChar;

/// Cap on nested groups and arguments; deeper input is emitted literally.
const MAX_DEPTH: usize = 32;

type Cell = (char, Style);

/// Translate a LaTeX math expression (without delimiters) into styled spans. `\\` line breaks
/// become `'\n'` characters inside the spans.
pub fn render_math_spans(expr: &str, base: Style) -> Vec<Span<'static>> {
    let mut parser = Parser::new(expr, true);
    let mut out = Out::default();
    parser.seq(&mut out, base, false, None);
    out.trim_end();
    coalesce(out.cells, base)
}

/// Lay out a display-math expression in two dimensions, one `Vec<Span>` per terminal row.
/// Returns `None` when it has no 2D construct or is wider than `max_width`; the caller then
/// falls back to [`render_math_spans`], which can wrap.
pub fn render_math_display(
    expr: &str,
    base: Style,
    max_width: usize,
) -> Option<Vec<Vec<Span<'static>>>> {
    let mut parser = Parser::new(expr, false);
    let rows = parser.grid_rows(base, true);
    if !parser.found_2d {
        return None;
    }
    let layout = grid(rows, GridKind::Align);
    if layout.width == 0 || layout.width > max_width {
        return None;
    }
    let rows = layout.rows.into_iter().map(|mut row| {
        while row.last().is_some_and(|c| c.0 == ' ') {
            row.pop();
        }
        // Blanks join the preceding run so padding never splits a span.
        let mut style = base;
        for cell in &mut row {
            if cell.0 == ' ' {
                cell.1 = style;
            }
            style = cell.1;
        }
        coalesce(row, base)
    });
    Some(rows.collect())
}

/// Merge adjacent cells of equal style into spans.
fn coalesce(cells: Vec<Cell>, base: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut text = String::new();
    let mut style = base;
    for (c, st) in cells {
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

fn cells_width(cells: &[Cell]) -> usize {
    cells.iter().map(|c| c.0.width().unwrap_or(0)).sum()
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Center,
    Right,
}

/// A rectangle of styled text. Rows may be shorter than `width`; the rest is blank.
#[derive(Debug)]
struct MathBox {
    rows: Vec<Vec<Cell>>,
    /// Display width.
    width: usize,
    /// Index of the row on the math axis, shared by horizontal neighbours.
    baseline: usize,
}

impl MathBox {
    /// One blank row of zero width.
    fn empty() -> Self {
        Self::from_cells(Vec::new())
    }

    fn from_cells(cells: Vec<Cell>) -> Self {
        Self { width: cells_width(&cells), rows: vec![cells], baseline: 0 }
    }

    /// Place boxes side by side with their baselines on one row.
    fn hcat(boxes: Vec<Self>) -> Self {
        let ascent = boxes.iter().map(|b| b.baseline).max().unwrap_or(0);
        let descent = boxes.iter().map(|b| b.rows.len() - b.baseline).max().unwrap_or(1);
        let mut rows: Vec<Vec<Cell>> = vec![Vec::new(); ascent + descent];
        let mut widths = vec![0; rows.len()];
        let mut x = 0;
        for b in boxes {
            let top = ascent - b.baseline;
            for (y, cells) in (top..).zip(b.rows) {
                if !cells.is_empty() {
                    let blank = (' ', Style::default());
                    rows[y].extend(std::iter::repeat_n(blank, x - widths[y]));
                    widths[y] = x + cells_width(&cells);
                    rows[y].extend(cells);
                }
            }
            x += b.width;
        }
        Self { rows, width: x, baseline: ascent }
    }

    /// Stack boxes left-aligned, with `gap` blank rows between neighbours when either is
    /// taller than one row. A lone box keeps its baseline; a stack is centered on the axis.
    fn vcat(mut boxes: Vec<Self>, gap: usize) -> Self {
        if boxes.len() == 1 {
            return boxes.remove(0);
        }
        let width = boxes.iter().map(|b| b.width).max().unwrap_or(0);
        let mut rows = Vec::new();
        let mut above = 1;
        for b in boxes {
            let height = b.rows.len();
            if !rows.is_empty() && above.max(height) > 1 {
                rows.extend(std::iter::repeat_n(Vec::new(), gap));
            }
            above = height;
            rows.extend(b.rows);
        }
        Self { baseline: rows.len() / 2, rows, width }
    }

    /// Widen to `width` columns, positioning the content by `align`.
    fn widen(self, width: usize, align: Align) -> Self {
        let free = width.saturating_sub(self.width);
        let left = match align {
            Align::Left => 0,
            Align::Center => free / 2,
            Align::Right => free,
        };
        let mut pad = Self::empty();
        pad.width = left;
        let mut widened = Self::hcat(vec![pad, self]);
        widened.width += free - left;
        widened
    }

    /// Stack boxes centered over each other, with the axis on row `baseline`.
    fn stack_centered(boxes: Vec<Self>, baseline: usize) -> Self {
        let width = boxes.iter().map(|b| b.width).max().unwrap_or(0);
        let boxes = boxes.into_iter().map(|b| b.widen(width, Align::Center)).collect();
        Self { baseline, ..Self::vcat(boxes, 0) }
    }

    /// Enclose in delimiters stretched to the full height.
    fn fenced(self, open: Option<char>, close: Option<char>, style: Style) -> Self {
        let (height, baseline) = (self.rows.len(), self.baseline);
        let side = |c: Option<char>| c.map(|c| tall_delimiter(c, height, baseline, style));
        let (open, close) = (side(open), side(close));
        Self::hcat(open.into_iter().chain([self]).chain(close).collect())
    }

    fn is_number(&self) -> bool {
        let is_digit = |c: char| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '−' | '+' | '%');
        self.rows.len() == 1 && self.rows[0].iter().all(|c| is_digit(c.0))
    }
}

/// `c` drawn over `height` rows. One without a stretched form stays on the baseline.
fn tall_delimiter(c: char, height: usize, baseline: usize, style: Style) -> MathBox {
    let (top, middle, bottom) = match c {
        _ if height == 1 => (c, c, c),
        '(' => ('⎛', '⎜', '⎝'),
        ')' => ('⎞', '⎟', '⎠'),
        '[' => ('⎡', '⎢', '⎣'),
        ']' => ('⎤', '⎥', '⎦'),
        '{' => ('⎧', '⎪', '⎩'),
        '}' => ('⎫', '⎪', '⎭'),
        '⌈' => ('⎡', '⎢', '⎢'),
        '⌉' => ('⎤', '⎥', '⎥'),
        '⌊' => ('⎢', '⎢', '⎣'),
        '⌋' => ('⎥', '⎥', '⎦'),
        '|' => ('│', '│', '│'),
        '‖' => ('║', '║', '║'),
        _ => {
            let mut rows = vec![Vec::new(); height];
            rows[baseline].push((c, style));
            return MathBox { rows, width: c.width().unwrap_or(0), baseline };
        }
    };
    let glyph = |y: usize| match c {
        _ if y == 0 => top,
        _ if y + 1 == height => bottom,
        '{' if y == height / 2 => '⎨',
        '}' if y == height / 2 => '⎬',
        _ => middle,
    };
    let rows = (0..height).map(|y| vec![(glyph(y), style)]).collect();
    MathBox { rows, width: 1, baseline }
}

#[derive(Clone, Copy, PartialEq)]
enum GridKind {
    Matrix,
    Cases,
    /// Alternating right- and left-aligned columns, meeting at each `&`.
    Align,
    /// Rows centered on each other.
    Gather,
}

impl GridKind {
    /// Layout and delimiters of a supported environment.
    fn of_env(name: &str) -> Option<(Self, Option<char>, Option<char>)> {
        Some(match name {
            "pmatrix" => (Self::Matrix, Some('('), Some(')')),
            "bmatrix" => (Self::Matrix, Some('['), Some(']')),
            "Bmatrix" => (Self::Matrix, Some('{'), Some('}')),
            "vmatrix" => (Self::Matrix, Some('|'), Some('|')),
            "Vmatrix" => (Self::Matrix, Some('‖'), Some('‖')),
            "matrix" | "smallmatrix" | "array" | "tabular" => (Self::Matrix, None, None),
            "cases" | "dcases" => (Self::Cases, Some('{'), None),
            "align" | "aligned" | "alignat" | "alignedat" | "split" | "multline" => {
                (Self::Align, None, None)
            }
            "gather" | "gathered" => (Self::Gather, None, None),
            _ => return None,
        })
    }
}

/// Lay out rows of cells, aligning columns horizontally and each row on its baseline.
fn grid(rows: Vec<Vec<MathBox>>, kind: GridKind) -> MathBox {
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut columns = Vec::with_capacity(cols);
    let mut filled = false;
    let mut gap = 0;
    for c in 0..cols {
        let cells = || rows.iter().filter_map(|row| row.get(c));
        let width = cells().map(|b| b.width).max().unwrap_or(0);
        let align = match kind {
            GridKind::Matrix if cells().all(MathBox::is_number) => Align::Right,
            GridKind::Matrix | GridKind::Gather => Align::Center,
            GridKind::Align if cols > 1 && c % 2 == 0 => Align::Right,
            GridKind::Align | GridKind::Cases => Align::Left,
        };
        // An all-blank column takes no space, so a leading `&` does not indent.
        gap = gap.max(if kind == GridKind::Align && c % 2 == 1 { 1 } else { 2 });
        let before = if filled && width > 0 { gap } else { 0 };
        if width > 0 {
            filled = true;
            gap = 0;
        }
        columns.push((before, width, align));
    }
    let rows = rows.into_iter().map(|row| {
        let cells = row.into_iter().zip(&columns).map(|(cell, &(before, width, align))| {
            let cell = cell.widen(width, align);
            let full = before + width;
            cell.widen(full, Align::Right)
        });
        MathBox::hcat(cells.collect())
    });
    MathBox::vcat(rows.collect(), 1)
}

/// A 2D box standing at cell `at` of an [`Out`].
struct Placed {
    at: usize,
    body: MathBox,
    /// Width before any scripts were attached.
    script_x: usize,
    /// A big operator, whose limits may overhang it.
    operator: bool,
}

impl Placed {
    /// Whether limits wider than the operator already leave a blank to its right.
    fn overhangs(&self) -> bool {
        self.operator && cells_width(&self.body.rows[self.body.baseline]) < self.body.width
    }
}

/// Operators spaced on both sides when next to a 2D box, even if the source has no spaces.
fn is_box_operator(c: char) -> bool {
    matches!(c, '=' | '+' | '-' | '<' | '>') || is_spaced_operator(c)
}

fn is_opener(c: char) -> bool {
    matches!(c, '(' | '[' | '{' | '|' | '‖' | '⟨' | '⌊' | '⌈')
}

/// Styled output buffer.
#[derive(Default)]
struct Out {
    cells: Vec<Cell>,
    /// 2D boxes in order of position; always empty in 1D mode.
    boxes: Vec<Placed>,
    /// The last item needs a separating space before a following letter or digit
    /// (`\sin\theta` -> `sin θ`, `\frac{1}{2}m` -> `1/2 m`).
    glue: bool,
}

impl Out {
    fn last(&self) -> Option<char> {
        self.cells.last().map(|c| c.0)
    }

    /// The 2D box in the last cell, if it holds one.
    fn last_box(&mut self) -> Option<&mut Placed> {
        let at = self.cells.len().checked_sub(1)?;
        self.boxes.last_mut().filter(|b| b.at == at)
    }

    /// Resolve pending `glue` before appending `c`.
    fn unglue(&mut self, c: char, style: Style) {
        if !std::mem::take(&mut self.glue) {
            return;
        }
        let Some(last) = self.last_box() else {
            if c.is_alphanumeric() {
                self.cells.push((' ', style));
            }
            return;
        };
        // Anything but a closer or punctuation would run into a fraction bar or bracket.
        let hugs = matches!(
            c,
            ' ' | ')' | ']' | '}' | ',' | '.' | ';' | ':' | '|' | '‖' | '⟩' | '⌋' | '⌉' | '!'
                | '，' | '。' | '；' | '：'
        );
        if !last.overhangs() && !hugs {
            self.cells.push((' ', style));
            self.glue = is_box_operator(c);
        }
    }

    fn push(&mut self, c: char, style: Style) {
        self.unglue(c, style);
        self.cells.push((c, style));
    }

    fn push_box(&mut self, body: MathBox, operator: bool, style: Style) {
        self.glue = false;
        let is_edge = |c: char| matches!(c, ' ' | '\n') || is_opener(c);
        if let Some(last) = self.last().filter(|&c| !is_edge(c)) {
            // `P=\frac{a}{b}`: space both sides of a binary operator.
            let op = self.cells.len() - 1;
            if is_box_operator(last) && op > 0 && !is_edge(self.cells[op - 1].0) {
                self.cells.insert(op, (' ', style));
            }
            self.cells.push((' ', style));
        }
        self.boxes.push(Placed { at: self.cells.len(), script_x: body.width, body, operator });
        self.cells.push(('\u{FFFC}', style));
        self.glue = true;
    }

    /// Append another buffer.
    fn append(&mut self, other: Out) {
        let Some(&(first, style)) = other.cells.first() else { return };
        self.unglue(first, style);
        let offset = self.cells.len();
        self.cells.extend(other.cells);
        self.boxes.extend(other.boxes.into_iter().map(|b| Placed { at: b.at + offset, ..b }));
        self.glue = other.glue;
    }

    /// Resolve the buffer into one box, stacking its lines.
    fn layout(mut self) -> MathBox {
        self.trim_end();
        let mut boxes = self.boxes.into_iter().peekable();
        let mut lines = Vec::new();
        let mut line = Vec::new();
        let mut run = Vec::new();
        for (i, cell) in self.cells.into_iter().enumerate() {
            if let Some(placed) = boxes.next_if(|b| b.at == i) {
                line.push(MathBox::from_cells(std::mem::take(&mut run)));
                line.push(placed.body);
            } else if cell.0 == '\n' {
                line.push(MathBox::from_cells(std::mem::take(&mut run)));
                lines.push(MathBox::hcat(std::mem::take(&mut line)));
            } else {
                run.push(cell);
            }
        }
        line.push(MathBox::from_cells(run));
        lines.push(MathBox::hcat(line));
        MathBox::vcat(lines, 1)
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
        let overhangs = self.last_box().is_some_and(|b| b.overhangs());
        if !overhangs && !matches!(self.last(), None | Some(' ' | '\n')) {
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
        if let Some(last) = self.last_box() {
            if !last.overhangs() {
                self.cells.push((' ', style));
            }
            return;
        }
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

/// What ended a grid cell.
#[derive(PartialEq)]
enum CellEnd {
    Column,
    Row,
    Grid,
}

struct Parser {
    src: Vec<char>,
    pos: usize,
    depth: usize,
    /// Open environments rendered in 1D.
    envs: Vec<Env>,
    /// Render everything in 1D: inline math, and scripts or radicands of display math.
    flat: bool,
    /// Whether any 2D construct was laid out.
    found_2d: bool,
}

impl Parser {
    fn new(expr: &str, flat: bool) -> Self {
        Self {
            src: expr.trim().chars().collect(),
            pos: 0,
            depth: 0,
            envs: Vec::new(),
            flat,
            found_2d: false,
        }
    }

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
        let flat = std::mem::replace(&mut self.flat, true);
        self.arg(&mut out, style, false);
        self.flat = flat;
        single_line(out)
    }

    /// Render one argument separately in 2D.
    fn sub_box(&mut self, style: Style) -> MathBox {
        let mut out = Out::default();
        self.arg(&mut out, style, false);
        out.layout()
    }

    /// Whether the command `\name` comes next.
    fn at_command(&self, name: &str) -> bool {
        let rest = &self.src[self.pos.min(self.src.len())..];
        let len = name.len() + 1;
        rest.first() == Some(&'\\')
            && rest.len() >= len
            && rest[1..len].iter().copied().eq(name.chars())
            && !rest.get(len).is_some_and(char::is_ascii_alphabetic)
    }

    /// Whether the current grid cell ends here. `open_envs` is the number of 1D environments
    /// that were open when the cell began; their `\end` belongs to the cell.
    fn cell_end(&self, open_envs: usize) -> Option<CellEnd> {
        match self.peek() {
            None => Some(CellEnd::Grid),
            Some('&') => Some(CellEnd::Column),
            Some('\\') if self.src.get(self.pos + 1) == Some(&'\\') => Some(CellEnd::Row),
            Some('\\') if self.envs.len() <= open_envs && self.at_command("end") => {
                Some(CellEnd::Grid)
            }
            _ => None,
        }
    }

    /// Parse `&`- and `\\`-separated cells up to `\end` (left unconsumed) or end of input.
    /// At `top` level a stray `\end` is skipped instead.
    fn grid_rows(&mut self, style: Style, top: bool) -> Vec<Vec<MathBox>> {
        let open_envs = self.envs.len();
        let mut rows = vec![Vec::new()];
        let mut row = 0;
        loop {
            let mut out = Out::default();
            let end = loop {
                match self.cell_end(open_envs) {
                    Some(CellEnd::Grid) if top && self.peek().is_some() => {}
                    Some(end) => break end,
                    None => {}
                }
                self.atom(&mut out, style, false);
            };
            rows[row].push(out.layout());
            match end {
                CellEnd::Grid => break,
                CellEnd::Column => self.pos += 1,
                CellEnd::Row => {
                    self.found_2d = true;
                    self.pos += 2;
                    self.eat('*');
                    self.skip_row_gap();
                    rows.push(Vec::new());
                    row += 1;
                }
            }
        }
        // A trailing `\\` (or `\\ \hline`) does not start another row.
        if row > 0 && rows[row].iter().all(|b| b.width == 0) {
            rows.pop();
        }
        rows
    }

    /// Lay out `\name` in 2D, or return `false` with nothing consumed to render it in 1D.
    fn command_2d(&mut self, out: &mut Out, style: Style, text: bool, name: &str) -> bool {
        match name {
            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let num = self.sub_box(style);
                let den = self.sub_box(style);
                let width = num.width.max(den.width).max(1);
                let bar = MathBox::from_cells(vec![('─', style); width]);
                let baseline = num.rows.len();
                let frac = MathBox::stack_centered(vec![num, bar, den], baseline);
                out.push_box(frac, false, style);
            }
            "sum" | "prod" | "coprod" | "int" | "iint" | "iiint" | "oint" | "bigcup" | "bigcap"
            | "bigoplus" | "bigotimes" | "lim" | "max" | "min" | "sup" | "inf" => {
                let Some([upper, lower]) = self.limits(style) else {
                    return false;
                };
                let op = symbol(name).unwrap_or(name);
                let op = op.chars().map(|c| (c, style)).collect();
                let baseline = usize::from(!upper.is_empty());
                let rows = [upper, op, lower].into_iter().filter(|cells| !cells.is_empty());
                let rows = rows.map(MathBox::from_cells).collect();
                out.push_box(MathBox::stack_centered(rows, baseline), true, style);
            }
            "begin" if self.depth < MAX_DEPTH => {
                let start = self.pos;
                let env = self.env_header();
                let Some((kind, open, close)) = env.as_deref().and_then(GridKind::of_env) else {
                    self.pos = start;
                    return false;
                };
                self.depth += 1;
                let rows = self.grid_rows(style, false);
                self.depth -= 1;
                if self.at_command("end") {
                    self.pos += "\\end".len();
                    self.raw_group();
                }
                let mut body = grid(rows, kind);
                body.baseline = body.rows.len() / 2;
                let pad = |side: Option<char>| usize::from(side.is_some());
                let width = body.width;
                let body = body
                    .widen(width + pad(open), Align::Right)
                    .widen(width + pad(open) + pad(close), Align::Left);
                out.push_box(body.fenced(open, close, style), false, style);
            }
            "left" if self.depth < MAX_DEPTH => {
                self.left_right(out, style, text);
                return true;
            }
            _ => return false,
        }
        self.found_2d = true;
        true
    }

    /// Upper and lower limits following a big operator; `None`, consuming nothing, if neither
    /// is present.
    fn limits(&mut self, style: Style) -> Option<[Vec<Cell>; 2]> {
        let start = self.pos;
        let mut limits = [Vec::new(), Vec::new()];
        loop {
            let save = self.pos;
            self.skip_ws();
            if self.at_command("limits") {
                self.pos += "\\limits".len();
                continue;
            }
            let slot = match self.peek() {
                Some('^') => 0,
                Some('_') => 1,
                _ => 2,
            };
            let dangling = matches!(self.src.get(self.pos + 1), None | Some('}' | '&'));
            if dangling || !limits.get(slot).is_some_and(Vec::is_empty) {
                self.pos = save;
                break;
            }
            self.pos += 1;
            limits[slot] = self.sub(style);
        }
        if limits.iter().all(Vec::is_empty) {
            self.pos = start;
            return None;
        }
        Some(limits)
    }

    /// `\left( ... \right)`, stretching the delimiters around tall content. Anything else,
    /// including an unmatched `\left`, comes out exactly as in 1D.
    fn left_right(&mut self, out: &mut Out, style: Style, text: bool) {
        let open_envs = self.envs.len();
        let ended = |p: &Self| p.peek() == Some('}') || p.cell_end(open_envs).is_some();
        // Counted before the delimiter too: `\left\left...` nests through it.
        self.depth += 1;
        let mut body = Out::default();
        if !self.null_or_angle(&mut body, style) && !ended(self) {
            self.atom(&mut body, style, text);
        }
        let open = body.cells.len();
        while !ended(self) && !self.at_command("right") {
            self.atom(&mut body, style, text);
        }
        if ended(self) {
            self.depth -= 1;
            out.append(body);
            return;
        }
        self.pos += "\\right".len();
        let mut close = Out::default();
        if !self.null_or_angle(&mut close, style) && !ended(self) {
            self.atom(&mut close, style, text);
        }
        self.depth -= 1;

        let tall = body.boxes.iter().any(|b| b.body.rows.len() > 1);
        let malformed = open > 1 || close.cells.len() > 1 || body.boxes.iter().any(|b| b.at < open);
        if !tall || malformed || !close.boxes.is_empty() {
            out.append(body);
            out.append(close);
            return;
        }
        let blanks = body.cells[open..].iter().take_while(|c| c.0 == ' ').count();
        let opener = body.cells.drain(..open + blanks).next().filter(|_| open == 1);
        for b in &mut body.boxes {
            b.at -= open + blanks;
        }
        let closer = close.cells.first().map(|c| c.0);
        let fenced = body.layout().fenced(opener.map(|c| c.0), closer, style);
        out.push_box(fenced, false, style);
    }

    /// The delimiters that mean something else outside `\left` and `\right`: `.`, `<`, `>`.
    fn null_or_angle(&mut self, out: &mut Out, style: Style) -> bool {
        self.skip_ws();
        match self.peek() {
            Some('.') => {}
            Some('<') => out.push('⟨', style),
            Some('>') => out.push('⟩', style),
            _ => return false,
        }
        self.pos += 1;
        true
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
        if !self.flat && self.command_2d(out, style, text, &name) {
            return;
        }
        match name.as_str() {
            "left" | "right" | "middle" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr"
            | "Bigl" | "Bigr" | "biggl" | "biggr" | "Biggl" | "Biggr" | "bigm" | "Bigm" => {
                self.null_or_angle(out, style);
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
                    let flat = std::mem::replace(&mut self.flat, true);
                    self.seq(&mut idx, style, false, Some(']'));
                    self.flat = flat;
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

    /// Name of the environment after `\begin`, without any `*`, skipping its arguments.
    fn env_header(&mut self) -> Option<String> {
        let raw = self.raw_group()?;
        let name = raw.trim().trim_end_matches('*');
        if matches!(name, "array" | "tabular") && self.peek() == Some('[') {
            while self.peek().is_some_and(|c| c != ']') {
                self.pos += 1;
            }
            self.eat(']');
        }
        // `\begin{pmatrix*}[r]`, `\begin{aligned}[t]`
        let positioned = matches!(name, "aligned" | "gathered") || raw.trim().ends_with("matrix*");
        if !self.flat
            && positioned
            && matches!(self.src[self.pos..], ['[', 'l' | 'c' | 'r' | 't' | 'b', ']', ..])
        {
            self.pos += 3;
        }
        if matches!(name, "array" | "tabular" | "alignat" | "alignedat") {
            self.raw_group();
        }
        Some(name.to_string())
    }

    fn begin_env(&mut self, out: &mut Out, style: Style) {
        let Some(name) = self.env_header() else {
            out.push_str("\\begin", style);
            return;
        };
        let (tabular, open, close) = match name.as_str() {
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
    if let Some(tall) = out.last_box().filter(|b| b.body.rows.len() > 1) {
        // Position alone marks a script at the corner of a tall box.
        let st = cells[0].1;
        let cells = match to_script(&cells, sup) {
            Some(s) => s.chars().map(|c| (c, st)).collect(),
            None => cells,
        };
        let body = &mut tall.body;
        let y = if sup { 0 } else { body.rows.len() - 1 };
        let row = &mut body.rows[y];
        let pad = tall.script_x.saturating_sub(cells_width(row));
        row.extend(std::iter::repeat_n((' ', style), pad));
        row.extend(cells);
        body.width = body.width.max(cells_width(row));
        out.glue = true;
        return;
    }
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
        "coprod" => "∐",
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

    fn display(expr: &str, width: usize) -> Option<Vec<String>> {
        let rows = render_math_display(expr, Style::default(), width)?;
        let text = |row: Vec<Span>| row.iter().map(|s| s.content.as_ref()).collect();
        Some(rows.into_iter().map(text).collect())
    }

    #[track_caller]
    fn check_display(expr: &str, want: &[&str]) {
        let got = display(expr, 80).unwrap_or_else(|| panic!("no 2D layout: {expr}"));
        assert_eq!(got, want, "source: {expr}\n{}", got.join("\n"));
    }

    const SCREENSHOT_MATRIX: &str = r"M(y) \approx \begin{pmatrix} 0 & 0 & 0.05 \\ 0 & 0 & 0.12 \\ 0 & 0 & 1.00 \end{pmatrix}, \quad \det(M(y)) = 0";

    #[test]
    fn display_matrix_is_centered_on_its_row() {
        check_display(
            SCREENSHOT_MATRIX,
            &[
                "       ⎛ 0  0  0.05 ⎞",
                "M(y) ≈ ⎜ 0  0  0.12 ⎟,  det(M(y)) = 0",
                "       ⎝ 0  0  1.00 ⎠",
            ],
        );
    }

    #[test]
    fn display_matrix_delimiters() {
        let env = |name: &str, body: &str| format!(r"\begin{{{name}}} {body} \end{{{name}}}");
        let two = r"1 & -2 \\ 10 & 4 \\";
        for (name, want) in [
            ("pmatrix", ["⎛  1  -2 ⎞", "⎝ 10   4 ⎠"]),
            ("bmatrix", ["⎡  1  -2 ⎤", "⎣ 10   4 ⎦"]),
            ("bmatrix*", ["⎡  1  -2 ⎤", "⎣ 10   4 ⎦"]),
            ("Bmatrix", ["⎧  1  -2 ⎫", "⎩ 10   4 ⎭"]),
            ("vmatrix", ["│  1  -2 │", "│ 10   4 │"]),
            ("Vmatrix", ["║  1  -2 ║", "║ 10   4 ║"]),
            ("matrix", [" 1  -2", "10   4"]),
        ] {
            check_display(&env(name, two), &want);
        }
        for (name, want) in [
            ("pmatrix", "( a  b )"),
            ("bmatrix", "[ a  b ]"),
            ("Bmatrix", "{ a  b }"),
            ("vmatrix", "| a  b |"),
            ("Vmatrix", "‖ a  b ‖"),
        ] {
            check_display(&env(name, "a & b"), &[want]);
        }
        check_display(
            &env("Bmatrix", r"a \\ b \\ c \\ d"),
            &["⎧ a ⎫", "⎪ b ⎪", "⎨ c ⎬", "⎩ d ⎭"],
        );
        check_display(
            r"\begin{array}[t]{c|c} a & bcd \\[4pt] \hline efg & h \end{array}",
            &[" a   bcd", "efg   h"],
        );
        check_display(
            r"\begin{pmatrix*}[r] 1 \\ 2 \end{pmatrix*}^T_k x",
            &["⎛ 1 ⎞ᵀ", "⎝ 2 ⎠ₖ x"],
        );
    }

    #[test]
    fn display_cases() {
        check_display(
            r"|x| = \begin{cases} x & \text{if } x \ge 0 \\ -x & \text{otherwise} \end{cases}",
            &["      ⎧ x   if x ≥ 0", "|x| = ⎩ -x  otherwise"],
        );
        check_display(
            r"f = \begin{cases} 1 & a \\ 0 & b \\ -1 & c \end{cases}",
            &["    ⎧ 1   a", "f = ⎨ 0   b", "    ⎩ -1  c"],
        );
    }

    #[test]
    fn display_columns_count_wide_chars() {
        check_display(
            r"\begin{cases} \text{速度} & v \\ ab & w \end{cases}",
            &["⎧ 速度  v", "⎩ ab    w"],
        );
        check_display(
            r"\begin{bmatrix} \text{小時} & \hat{x} \\ ab & y \end{bmatrix}",
            &["⎡ 小時  x\u{302} ⎤", "⎣  ab   y ⎦"],
        );
    }

    #[test]
    fn display_fractions() {
        check_display(r"x = \frac{a + b}{c}", &["    a + b", "x = ─────", "      c"]);
        check_display(
            r"-\frac{1}{2}m\frac{a}{b}=c",
            &["  1   a", "- ─ m ─ = c", "  2   b"],
        );
        check_display(
            r"\frac{1}{1 + \frac{a}{b}}",
            &["  1", "─────", "    a", "1 + ─", "    b"],
        );
        check_display(
            r"\begin{pmatrix} \frac{1}{2} & 0 \\ 0 & x \end{pmatrix}",
            &["⎛ 1    ⎞", "⎜ ─  0 ⎟", "⎜ 2    ⎟", "⎜      ⎟", "⎝ 0  x ⎠"],
        );
        check_display(r"P(A)=\frac{a}{b}.", &["       a", "P(A) = ─.", "       b"]);
        // Scripts and radicands stay compact.
        check_display(
            r"e^{\frac{1}{2}} \frac{\sqrt{\frac{a}{b}}}{2}",
            &["        √(a/b)", "e^(1/2) ──────", "          2"],
        );
    }

    #[test]
    fn display_stretches_left_right() {
        check_display(
            r"\left( \frac{a}{b} \right)^2 + \left(c\right)",
            &["⎛a⎞²", "⎜─⎟  + (c)", "⎝b⎠"],
        );
        check_display(
            r"\left. \frac{df}{dx} \right|_{x=0}",
            &["df│", "──│", "dx│ₓ₌₀"],
        );
        // Unmatched or short: same as 1D.
        check_display(r"\frac{a}{b} \left[ c", &["a", "─ [ c", "b"]);
    }

    #[test]
    fn display_operator_limits() {
        let want = [" n", " ∑ xᵢ²", "i=1"];
        check_display(r"\sum_{i=1}^{n} x_i^2", &want);
        check_display(r"\sum\limits^n_{i=1}x_i^2", &want);
        check_display(r"\int_0^\infty f", &["∞", "∫ f", "0"]);
        check_display(r"\lim_{x \to 0} f(x)", &[" lim f(x)", "x → 0"]);
        check_display(
            r"\sum_{i=1}^n \frac{a}{b}",
            &[" n  a", " ∑  ─", "i=1 b"],
        );
        check_display(r"\coprod_i \max_j x", &["∐ max x", "i  j"]);
    }

    #[test]
    fn display_aligned_rows() {
        check_display(
            r"\begin{align*} f(x) &= a + b \\[2pt] &= c && \text{by (1)} \end{align*}",
            &["f(x) = a + b", "     = c      by (1)"],
        );
        check_display(
            r"\begin{aligned} x &= \frac{a}{b} \\ yy &= 1 \\ z &= 2 \end{aligned}",
            &["     a", " x = ─", "     b", "", "yy = 1", " z = 2"],
        );
        check_display(r"\begin{gather} abc \\ d \end{gather}", &["abc", " d"]);
        check_display(r"a = b \\ cc = d", &["a = b", "cc = d"]);
        check_display(r"a &= b \\ cc &= d", &[" a = b", "cc = d"]);
        check_display(
            r"\begin{equation} a \\ b \end{equation}",
            &["a", "b"],
        );
    }

    #[test]
    fn display_keeps_styles_and_merges_spans() {
        let rows = render_math_display(
            r"\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
            Style::default(),
            80,
        )
        .unwrap();
        assert_eq!(rows[0].len(), 1);
        let texts: Vec<&str> = rows[1].iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(texts, ["A ", "= ⎣ 3  4 ⎦"]);
        assert!(rows[1][0].style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn display_falls_back_when_narrow_or_one_dimensional() {
        let full = display(SCREENSHOT_MATRIX, 80).unwrap();
        let width = full[1].chars().count();
        assert_eq!(display(SCREENSHOT_MATRIX, width), Some(full));
        assert_eq!(display(SCREENSHOT_MATRIX, width - 1), None);
        for src in [
            "",
            r"\\",
            "E = mc^2",
            SCREENSHOT,
            r"\sum x_i",
            r"\max(a, b)",
            r"x^{\frac{1}{2}}",
            r"\left( a \right)",
            r"\begin{equation} a = b \end{equation}",
        ] {
            assert_eq!(display(src, 80), None, "source: {src}");
        }
    }

    #[test]
    fn malformed_display_math_never_panics() {
        let nested = r"\left\{ \begin{cases} \frac{\sum_{i}^{n} x}{\begin{bmatrix} a & b \\ c \end{bmatrix}^T} & x \\ \left( y \right. \end{cases} \right\} \\ z";
        for (i, _) in nested.char_indices() {
            display(&nested[..i], 200);
            display(&nested[i..], 200);
        }
        for unit in [
            "{", "\\frac", "\\frac{", "\\frac{a}{b}", "\\sum_", "\\sum_{", "\\left", "\\left(", "\\left(\\frac{a}{b}",
            "\\right", "\\begin{a}", "\\begin{pmatrix}", "\\end{pmatrix}", "\\begin{", "&", "\\\\", "}", "^T",
        ] {
            display(&unit.repeat(5_000), usize::MAX);
        }
        check_display(r"\frac{a}{b} } c", &["a", "─ } c", "b"]);
    }
}
