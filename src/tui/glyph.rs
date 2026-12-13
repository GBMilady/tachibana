//! The glyphs of the TUI: the named ones the chrome and the controls are drawn with, the
//! ASCII set that can stand in for them (the "Glyphs" setting), and the one rule the layout
//! needs of every character on screen.
//!
//! The rule: **a cell holds one character that is one cell wide.** The layout counts cells,
//! so a wide character (an emoji, a CJK ideograph), a combining mark or a zero-width
//! character would shift or overdraw what stands beside it. Any character of width one may
//! be drawn; `one_cell` is the check and the test `every_drawn_cell_is_one_cell_wide` holds
//! every view to it.
//!
//! What the chrome itself draws beyond ASCII is a short list (`CHROME`): box drawing, block
//! elements, the four arrows, a few geometric shapes, and `× · ² … ¶`. `to_ascii` swaps
//! those for plain ASCII.

use ratatui::buffer::Buffer;

/// The glyphs the chrome and the controls draw beyond printable ASCII: the ones `ascii` has
/// a stand-in for, and one line to try a font with (Settings, About).
pub const CHROME: &str = "─│┌┐└┘├┤┬┴┼━█░▒▌▀▄←↑→↓■□▲▼▸◂▴▾●○◆◇×·²…¶";

/// The caret of the focused section's title and of a cursor row; "run" on the primary button.
pub const CARET: &str = "▸";
/// "Less" on a stepper; "move left".
pub const BACK: &str = "◂";
/// Ascending sort; a balloon pointing up at its target.
pub const UP: &str = "▴";
/// Descending sort; a balloon pointing down at its target; a menu that opens.
pub const DOWN: &str = "▾";
/// The lamp, a running tab's dot, "on" in a menu or a setting.
pub const ON: &str = "●";
/// "Off" in a menu or a setting; the lamp's other phase without colour.
pub const OFF: &str = "○";
/// "Stop" on the primary button.
pub const STOP: &str = "■";
/// The best row of a table.
pub const BEST: &str = "◆";
/// Remove.
pub const REMOVE: &str = "×";
/// Something was cut here.
pub const ELLIPSIS: &str = "…";
/// A newline inside a one-line cell.
pub const NEWLINE: &str = "¶";
/// The text cursor of a box that does not own the terminal's cursor; the streaming cursor.
pub const CURSOR: &str = "▌";
/// A rule, and the heavy rule under the active tab.
pub const RULE: &str = "─";
pub const RULE_HEAVY: &str = "━";
/// A column rule; the track of a scrollbar.
pub const VRULE: &str = "│";
/// The thumb of a scrollbar; the filled part of a bar.
pub const FULL: &str = "█";
/// The empty part of a bar.
pub const EMPTY: &str = "░";

/// Whether a character fills exactly one cell: the one thing the layout needs of whatever is
/// drawn. Wide characters, combining marks, zero-width and control characters do not.
#[cfg(test)]
pub fn one_cell(c: char) -> bool {
    unicode_width::UnicodeWidthChar::width(c) == Some(1)
}

/// The characters of `text` that do not fill one cell, each once, in order of code point (a
/// newline is not drawn and is left out).
#[cfg(test)]
pub fn not_one_cell(text: &str) -> Vec<char> {
    let mut bad: Vec<char> = text.chars().filter(|c| !one_cell(*c) && *c != '\n').collect();
    bad.sort_unstable();
    bad.dedup();
    bad
}

/// The set the screen is drawn with (the "Glyphs" setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlyphSet {
    #[default]
    Full,
    /// ASCII in place of the glyphs of `CHROME`, for a console or a font without them.
    Ascii,
}

/// The ASCII stand-in of a glyph of `CHROME`: `- | + > < ^ v * o # x ~`, and where those
/// twelve would lose a distinction `=` (the heavy rule), `.` (the empty part of a bar, a
/// space in a token), `2` and `$` (a newline, as `vi` shows it). Every other character is
/// returned as it is: ASCII, and the glyphs of data (a braille plot of the lab, a character
/// of a model's text), which have no stand-in.
pub fn ascii(c: char) -> char {
    match c {
        '─' => '-',
        '━' => '=',
        '│' => '|',
        '┌' | '┐' | '└' | '┘' | '├' | '┤' | '┬' | '┴' | '┼' => '+',
        '█' | '▌' | '▀' | '▄' | '■' => '#',
        '░' | '▒' | '·' => '.',
        '←' | '◂' => '<',
        '→' | '▸' => '>',
        '↑' | '▲' | '▴' => '^',
        '↓' | '▼' | '▾' => 'v',
        '●' | '◆' => '*',
        '○' | '□' | '◇' => 'o',
        '×' => 'x',
        '²' => '2',
        '…' => '~',
        '¶' => '$',
        // a control character of a model's text, as `show_controls` leaves it
        '\u{2400}'..='\u{2421}' | '\u{fffd}' => '?',
        other => other,
    }
}

/// Replaces every control character in a drawn frame by its picture (`␀` to `␟`, `␡`; `�`
/// for the rest), one cell wide like what it replaces. A model's text may hold any byte, and
/// a control character in a cell would be sent to the terminal as it is: it shows nothing,
/// or moves the cursor, or rings the bell. `ui::draw` runs it on every frame, so no view can
/// let one through.
pub fn show_controls(buf: &mut Buffer) {
    for cell in buf.content.iter_mut() {
        let mut chars = cell.symbol().chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if c.is_control() {
                let mut b = [0u8; 4];
                cell.set_symbol(picture(c).encode_utf8(&mut b));
            }
        }
    }
}

/// A control character as it is shown: its picture (`␀` to `␟`, `␡`), or `�` for one that
/// has none. Every other character is returned as it is. Text that is measured before it
/// is drawn (`ui::fit`) is mapped with this first, so that what is counted is what is drawn.
pub fn picture(c: char) -> char {
    if !c.is_control() {
        return c;
    }
    match c as u32 {
        n @ 0..=0x1f => char::from_u32(0x2400 + n).unwrap_or('\u{fffd}'),
        0x7f => '\u{2421}',
        _ => '\u{fffd}',
    }
}

/// Rewrites a drawn frame in ASCII: every cell that holds a glyph of `CHROME` gets its
/// stand-in. `ui::draw` runs it last when the app's glyph set is `Ascii`.
pub fn to_ascii(buf: &mut Buffer) {
    for cell in buf.content.iter_mut() {
        let mut chars = cell.symbol().chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            let a = ascii(c);
            if a != c {
                let mut b = [0u8; 4];
                cell.set_symbol(a.encode_utf8(&mut b));
            }
        }
    }
}

/// The cells of a drawn frame that do not hold exactly one character one cell wide:
/// (character, number of cells), in order of code point. Every character of such a cell is
/// counted, so a combining mark shows up beside its base.
#[cfg(test)]
pub fn not_one_cell_in(buf: &Buffer) -> Vec<(char, usize)> {
    let mut count: std::collections::BTreeMap<char, usize> = std::collections::BTreeMap::new();
    for cell in buf.content.iter() {
        let s = cell.symbol();
        let mut chars = s.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if one_cell(c) {
                continue;
            }
        }
        for c in s.chars() {
            *count.entry(c).or_default() += 1;
        }
    }
    count.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::layout::Rect;

    /// The glyphs of the chrome are thirty-nine characters, each one cell wide and not
    /// ASCII, none twice; every named glyph is one of them; and the width rule tells a
    /// one-cell character from a wide one, a combining mark and a control character.
    #[test]
    fn the_chrome_glyphs_are_one_cell_wide() {
        let all: Vec<char> = CHROME.chars().collect();
        assert_eq!(all.len(), 39);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), all.len(), "no character twice");
        for c in &all {
            assert!(!c.is_ascii() && one_cell(*c), "{c:?} is one cell wide and not ASCII");
        }
        assert!((' '..='~').all(one_cell));
        for g in [CARET, BACK, UP, DOWN, ON, OFF, STOP, BEST, REMOVE, ELLIPSIS, NEWLINE, CURSOR, RULE, RULE_HEAVY, VRULE, FULL, EMPTY] {
            assert!(g.chars().count() == 1 && g.chars().all(|c| CHROME.contains(c)), "{g:?}");
        }
        // any character of width one may be drawn: a braille cell of a plot, a check mark
        for c in "⣿⠁✓┆∅▶≥Δ".chars() {
            assert!(one_cell(c), "{c:?}");
        }
        // and these may not: two cells wide, no cell at all, a control character
        for c in "漢😀\u{301}\u{200b}\t\u{1b}".chars() {
            assert!(!one_cell(c), "{c:?}");
        }
        assert_eq!(not_one_cell("10×128 · ok\n漢 e\u{301}"), vec!['\u{301}', '漢']);
    }

    /// Every glyph of the chrome has an ASCII stand-in, and a frame rewritten with them
    /// holds ASCII where it held those glyphs; a glyph of data is left as it is.
    #[test]
    fn ascii_set_covers_the_chrome_glyphs() {
        for c in CHROME.chars() {
            let a = ascii(c);
            assert!(a.is_ascii_graphic(), "{c:?} -> {a:?}");
        }
        assert_eq!(ascii('q'), 'q');
        let mut buf = Buffer::empty(Rect::new(0, 0, 8, 1));
        buf.set_string(0, 0, "▸ a─┤█…⣿", ratatui::style::Style::default());
        to_ascii(&mut buf);
        let line: String = buf.content.iter().map(|c| c.symbol()).collect();
        assert_eq!(line, "> a-+#~⣿");
        assert_eq!(not_one_cell_in(&buf), Vec::new());
        let mut wide = Buffer::empty(Rect::new(0, 0, 4, 1));
        wide.set_string(0, 0, "a漢", ratatui::style::Style::default());
        assert_eq!(not_one_cell_in(&wide), vec![('漢', 1)]);
    }

    /// A control character in a cell is shown as its picture, one cell wide, and as `?` in
    /// ASCII; everything else is left alone.
    #[test]
    fn control_characters_never_reach_the_terminal() {
        let mut buf = Buffer::empty(Rect::new(0, 0, 6, 1));
        for (x, c) in ['a', '\u{6}', '\u{1b}', '\u{7f}', '\u{85}', '▸'].into_iter().enumerate() {
            let mut b = [0u8; 4];
            buf[(x as u16, 0)].set_symbol(c.encode_utf8(&mut b));
        }
        assert_eq!(not_one_cell_in(&buf).len(), 4);
        show_controls(&mut buf);
        let line: String = buf.content.iter().map(|c| c.symbol()).collect();
        assert_eq!(line, "a\u{2406}\u{241b}\u{2421}\u{fffd}▸");
        assert_eq!(not_one_cell_in(&buf), Vec::new());
        to_ascii(&mut buf);
        let line: String = buf.content.iter().map(|c| c.symbol()).collect();
        assert_eq!(line, "a????>");
    }
}
