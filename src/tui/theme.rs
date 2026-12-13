//! Colours as roles. Drawing code never names a hue: it asks for a role (`fg(Role::Muted)`,
//! `on(Role::Text, Role::Sel)`) and the active theme answers. A theme is one row of the
//! table every front end shares (`tachibana::themes::THEMES`: for every role a 24-bit value
//! and a hand-picked index of the 256-colour palette); this file is the terminal's side of
//! it, the mapping of a role to a terminal colour at a depth.
//!
//! Three colour depths: 24-bit, 256 colours, and none (`NO_COLOR`), where every role is drawn
//! with attributes only so that nothing is told by colour alone.
//!
//! The active theme and depth are per thread: the TUI draws on one thread, and `ui::draw`
//! activates the app's own (`App::theme`, `App::depth`) at the start of every frame. A thread
//! that never activated anything draws `DEFAULT` in 24-bit.
//!
//! Adding a theme is described in `src/themes.rs`. The tests below hold every theme of the
//! table to the contrast floors and the distinctness rules a theme is designed against.

use ratatui::style::{Color, Modifier, Style};
use std::cell::Cell;
use tachibana::themes;

pub use tachibana::themes::{heat, Role};

/// How many colours the terminal is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Depth {
    /// 24-bit colour.
    #[default]
    True,
    /// The 256-colour palette: each role's hand-picked index.
    Indexed,
    /// No colour: attributes only (`NO_COLOR`).
    None,
}

impl Depth {
    /// The depth the environment asks for: `NO_COLOR` set (to anything) means none;
    /// `COLORTERM` containing `truecolor` or `24bit` means 24-bit; otherwise 256 colours.
    pub fn from_env(no_color: Option<&str>, colorterm: Option<&str>) -> Depth {
        if no_color.is_some() {
            return Depth::None;
        }
        match colorterm {
            Some(c) if c.contains("truecolor") || c.contains("24bit") => Depth::True,
            _ => Depth::Indexed,
        }
    }

    /// `from_env` over the process environment. `tui::run` calls it once, at start: it is
    /// what the depth setting `auto` means.
    pub fn detect() -> Depth {
        Depth::from_env(std::env::var("NO_COLOR").ok().as_deref(), std::env::var("COLORTERM").ok().as_deref())
    }
}

/// How many themes the table has.
const COUNT: usize = themes::THEMES.len();

/// A theme of the shared table, by its place in it. The order is the order a list shows
/// them in; `name` is what the "Theme" setting stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemeId(usize);

impl ThemeId {
    /// Every theme, in display order.
    pub const ALL: [ThemeId; COUNT] = {
        let mut all = [ThemeId(0); COUNT];
        let mut i = 0;
        while i < COUNT {
            all[i] = ThemeId(i);
            i += 1;
        }
        all
    };

    /// Its row of the table, as the terminal draws it.
    pub const fn theme(self) -> Theme {
        Theme(&themes::THEMES[self.0])
    }

    /// What the "Theme" setting stores: lower-case words joined by hyphens.
    pub const fn name(self) -> &'static str {
        themes::THEMES[self.0].name
    }

    /// The name as a list shows it.
    #[cfg(test)]
    pub const fn label(self) -> &'static str {
        themes::THEMES[self.0].label
    }

    /// One sentence about the theme.
    pub const fn about(self) -> &'static str {
        themes::THEMES[self.0].description
    }

    /// A light page: dark text on a pale field.
    #[cfg(test)]
    pub fn light(self) -> bool {
        themes::THEMES[self.0].kind == "light"
    }

    /// The theme of a name, whatever its case; `None` for a name that is not a theme.
    pub fn from_name(name: &str) -> Option<ThemeId> {
        ThemeId::ALL.into_iter().find(|t| t.name().eq_ignore_ascii_case(name))
    }

    /// The theme of a name the table is known to have (a test names one).
    #[cfg(test)]
    pub fn of(name: &str) -> ThemeId {
        ThemeId::from_name(name).unwrap_or_else(|| panic!("no theme is called {name:?}"))
    }

    /// The theme of a name, found when this file is compiled: a name the table does not
    /// have does not compile.
    const fn named(name: &str) -> ThemeId {
        let want = name.as_bytes();
        let mut i = 0;
        while i < COUNT {
            let have = themes::THEMES[i].name.as_bytes();
            let mut same = have.len() == want.len();
            let mut at = 0;
            while same && at < want.len() {
                same = have[at] == want[at];
                at += 1;
            }
            if same {
                return ThemeId(i);
            }
            i += 1;
        }
        panic!("the table of themes has no theme of this name")
    }
}

impl Default for ThemeId {
    fn default() -> Self {
        DEFAULT
    }
}

/// The theme a thread draws with until it activates another: the colours the TUI has always
/// had. The app activates its own at the start of every frame (`App::theme`, from the
/// `display.theme` setting, whose default is `themes::DEFAULT`): this is only what a thread
/// that never drew a frame answers with.
pub const DEFAULT: ThemeId = ThemeId::named("classic");

/// One theme of the table as the terminal draws it. It reads as its row (`name`, `label`,
/// `description`, `kind`) and answers with terminal colours.
#[derive(Debug, Clone, Copy)]
pub struct Theme(&'static themes::Theme);

impl std::ops::Deref for Theme {
    type Target = themes::Theme;
    fn deref(&self) -> &themes::Theme {
        self.0
    }
}

impl Theme {
    /// The 24-bit colour of a role.
    pub const fn rgb(&self, r: Role) -> Color {
        let v = self.0.roles[r as usize].0;
        Color::Rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
    }

    /// The 256-colour palette entry of a role.
    pub const fn indexed(&self, r: Role) -> Color {
        Color::Indexed(self.0.roles[r as usize].1)
    }

    /// The colour of a role at a depth; `Color::Reset` (the terminal's own) without colour.
    pub const fn color(&self, r: Role, depth: Depth) -> Color {
        match depth {
            Depth::True => self.rgb(r),
            Depth::Indexed => self.indexed(r),
            Depth::None => Color::Reset,
        }
    }
}

thread_local! {
    static ACTIVE: Cell<(ThemeId, Depth)> = const { Cell::new((DEFAULT, Depth::True)) };
}

/// Makes a theme and a depth the ones this thread draws with.
pub fn activate(id: ThemeId, depth: Depth) {
    ACTIVE.with(|a| a.set((id, depth)));
}

/// The theme and depth this thread draws with.
pub fn active() -> (ThemeId, Depth) {
    ACTIVE.with(|a| a.get())
}

/// The colour of a role in the active theme at the active depth (`Color::Reset` without
/// colour). For a single cell or a border; text takes `fg` or `on`, which also carry what
/// stands in for the colour when there is none.
pub fn color(r: Role) -> Color {
    let (id, depth) = active();
    id.theme().color(r, depth)
}

/// What stands in for a text role when there is no colour: muted and faint are dim, focus
/// and accent bold, a warning and an error bold (and carry `!` / `×` in their text), the
/// heat steps plain, underlined, bold underlined, reversed.
fn twin(r: Role) -> Modifier {
    match r {
        Role::Muted | Role::Faint => Modifier::DIM,
        Role::Focus | Role::Accent | Role::Warn | Role::Error => Modifier::BOLD,
        Role::Heat1 => Modifier::UNDERLINED,
        Role::Heat2 => Modifier::BOLD.union(Modifier::UNDERLINED),
        Role::Heat3 => Modifier::REVERSED,
        _ => Modifier::empty(),
    }
}

/// Text in a role on the page.
pub fn fg(r: Role) -> Style {
    on(r, Role::Surface)
}

/// Text in a role on another background: `Raised` (a bar, a floating box), `Sel` (the cursor
/// row of the focused list) or `Accent` (the primary button). Without colour a `Sel` or
/// `Accent` background is drawn reversed and a `Raised` one not at all.
pub fn on(r: Role, bg: Role) -> Style {
    let (id, depth) = active();
    let t = id.theme();
    let style = Style::default().fg(t.color(r, depth)).bg(t.color(bg, depth));
    if depth != Depth::None {
        return style;
    }
    let mut m = twin(r);
    if matches!(bg, Role::Sel | Role::Accent) {
        m |= Modifier::REVERSED;
    }
    style.add_modifier(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tachibana::settings;

    fn channel(c: u8) -> f64 {
        let c = c as f64 / 255.0;
        if c <= 0.03928 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    fn rgb8(c: Color) -> [u8; 3] {
        let Color::Rgb(r, g, b) = c else { panic!("not a 24-bit colour: {c:?}") };
        [r, g, b]
    }

    fn luminance(c: Color) -> f64 {
        let [r, g, b] = rgb8(c);
        0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
    }

    /// The WCAG contrast ratio of two colours.
    fn contrast(a: Color, b: Color) -> f64 {
        let (la, lb) = (luminance(a), luminance(b));
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    /// A colour in OKLab: lightness, then the two chromatic axes.
    fn oklab(c: Color) -> [f64; 3] {
        let [r, g, b] = rgb8(c).map(channel);
        let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
        let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
        let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
        [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s]
    }

    /// Colour difference: the distance in OKLab, times 100. About 2 is just noticeable; 10
    /// is plainly two colours.
    fn de(a: Color, b: Color) -> f64 {
        let (a, b) = (oklab(a), oklab(b));
        100.0 * ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    /// Chromatic distance: the same with lightness left out, so how far apart two colours are
    /// in hue and colourfulness. Unlike a hue angle it stays meaningful for a pale colour.
    fn dc(a: Color, b: Color) -> f64 {
        let (a, b) = (oklab(a), oklab(b));
        100.0 * (a[1] - b[1]).hypot(a[2] - b[2])
    }

    /// The angle between the hues of two colours, in degrees (0 to 180).
    fn dhue(a: Color, b: Color) -> f64 {
        let hue = |c: Color| {
            let [_, a, b] = oklab(c);
            b.atan2(a).to_degrees().rem_euclid(360.0)
        };
        let d = (hue(a) - hue(b)).abs() % 360.0;
        d.min(360.0 - d)
    }

    /// The 24-bit value of an entry of the 256-colour palette (16 and up).
    fn xterm(i: u8) -> Color {
        if i >= 232 {
            let v = 8 + 10 * (i - 232);
            return Color::Rgb(v, v, v);
        }
        let levels = [0u8, 95, 135, 175, 215, 255];
        let j = (i - 16) as usize;
        Color::Rgb(levels[j / 36], levels[(j / 6) % 6], levels[j % 6])
    }

    fn index_of(t: Theme, r: Role) -> u8 {
        match t.indexed(r) {
            Color::Indexed(i) => i,
            other => panic!("{other:?}"),
        }
    }

    /// A role as `tools/themes.json` names it.
    fn role_name(r: Role) -> String {
        format!("{r:?}").to_lowercase()
    }

    /// The four palettes that were free to choose: the rules hold them to their targets, the
    /// other themes to their floors.
    const FREE: [ThemeId; 4] = [ThemeId::named("minimal"), ThemeId::named("cyberpunk"), ThemeId::named("ocean"), ThemeId::named("retro")];

    /// The groups whose members must be different entries of the 256-colour palette.
    const GROUPS_256: [&[Role]; 6] = [
        &[Role::Surface, Role::Raised, Role::Sel],
        &[Role::Text, Role::Muted, Role::Faint],
        &[Role::N64, Role::Fp32],
        &[Role::Dense, Role::Moe],
        &[Role::Heat1, Role::Heat2, Role::Heat3],
        &[Role::Good, Role::Warn, Role::Error],
    ];

    /// Every role of every theme has a value at both depths, every theme has a name, a label
    /// and a sentence, its kind is what its page is, and the list is in display order.
    #[test]
    fn every_role_of_every_theme_is_defined() {
        assert_eq!(Role::ALL.len(), Role::COUNT);
        for (i, r) in Role::ALL.into_iter().enumerate() {
            assert_eq!(r as usize, i, "Role::ALL is in declaration order ({r:?})");
        }
        for (n, id) in ThemeId::ALL.into_iter().enumerate() {
            let t = id.theme();
            assert!(ThemeId::ALL[..n].iter().all(|o| *o != id && o.name() != t.name && !o.label().eq_ignore_ascii_case(t.label)), "{} is listed twice", t.name);
            assert_eq!((id.name(), id.label(), id.about(), id.light()), (t.name, t.label, t.description, t.kind == "light"));
            assert!(!t.name.is_empty() && t.name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "{:?}: a name is lower-case words joined by hyphens", t.name);
            // ASCII, so that a label and a sentence draw with any glyph set
            assert!(!t.label.is_empty() && t.label.is_ascii(), "{}: {:?}", t.name, t.label);
            assert!(t.description.is_ascii() && t.description.ends_with('.') && !t.description.contains('\n') && t.description.len() <= 160, "{}: one sentence, {:?}", t.name, t.description);
            for r in Role::ALL {
                assert!(matches!(t.rgb(r), Color::Rgb(..)), "{} {r:?}", t.name);
                let Color::Indexed(i) = t.indexed(r) else { panic!("{} {r:?}", t.name) };
                assert!(i >= 16, "{} {r:?}: index {i} is one of the 16 colours a terminal lets the user redefine", t.name);
                assert_eq!((t.color(r, Depth::True), t.color(r, Depth::Indexed), t.color(r, Depth::None)), (t.rgb(r), t.indexed(r), Color::Reset));
            }
            // a light theme is one whose page is bright, and brighter than its text
            let page = luminance(t.rgb(Role::Surface));
            assert_eq!(t.kind == "light", page > luminance(t.rgb(Role::Text)), "{}", t.name);
            assert_eq!(t.kind == "light", page >= 0.2, "{}: the page has luminance {page:.3}", t.name);
            assert!(t.kind == "light" || t.kind == "dark", "{}: {:?}", t.name, t.kind);
        }
        // display order: the project's own, the community palettes, then four more of ours
        let names: Vec<&str> = ThemeId::ALL.iter().map(|t| t.name()).collect();
        assert_eq!(names.len(), 18);
        assert_eq!(names[..4], ["copland", "night", "silver", "classic"]);
        assert_eq!(names[4..14], ["dracula", "catppuccin-mocha", "catppuccin-latte", "solarized-dark", "solarized-light", "nord", "gruvbox-dark", "gruvbox-light", "tokyo-night", "rose-pine"]);
        assert_eq!(names[14..], ["minimal", "cyberpunk", "ocean", "retro"]);
        assert_eq!(ThemeId::ALL.iter().filter(|t| t.light()).map(|t| t.name()).collect::<Vec<_>>(), ["silver", "catppuccin-latte", "solarized-light", "gruvbox-light"]);
        assert_eq!((DEFAULT, ThemeId::default()), (ThemeId::named("classic"), ThemeId::named("classic")), "today's colours stay the default of the module");
    }

    /// A theme is found by its name, whatever the case, and by nothing else.
    #[test]
    fn from_name_round_trips_every_name() {
        for id in ThemeId::ALL {
            assert_eq!(ThemeId::from_name(id.name()), Some(id));
            assert_eq!(ThemeId::from_name(&id.name().to_uppercase()), Some(id), "{}", id.name());
            assert_eq!(ThemeId::from_name(&format!("{} ", id.name())), None, "a name is not trimmed here: the setting stores it exact");
        }
        assert_eq!(ThemeId::from_name("Catppuccin-Mocha"), Some(ThemeId::named("catppuccin-mocha")));
        assert_eq!(ThemeId::from_name("Catppuccin Mocha"), None, "a label is not a name");
        for unknown in ["", "monokai", "solarized", "default"] {
            assert_eq!(ThemeId::from_name(unknown), None, "{unknown:?}");
        }
    }

    /// The "Theme" setting offers exactly the themes of this module: the same names with the
    /// same labels in the same order. The settings module is in the library crate and cannot
    /// see this one, so the list is written in both places and this test keeps them equal.
    #[test]
    fn the_theme_setting_names_every_theme_in_order() {
        let def = settings::def(settings::key::THEME).expect("the display.theme setting");
        let offered: Vec<(String, &str)> = def.choices().into_iter().map(|(v, label)| (v.as_str().expect("a theme is stored as a string").to_string(), label)).collect();
        let themes: Vec<(String, &str)> = ThemeId::ALL.iter().map(|t| (t.name().to_string(), t.label())).collect();
        assert_eq!(offered, themes, "src/settings.rs (display.theme) and tools/themes.json differ: `tools/gen_themes.py --settings` prints the list");
        // the setting's default, and every value it accepts, is a theme
        let default = def.default_value();
        assert!(ThemeId::from_name(default.as_str().unwrap()).is_some(), "the default {default} is not a theme");
        for id in ThemeId::ALL {
            assert_eq!(def.check(&serde_json::json!(id.name())), Ok(serde_json::json!(id.name())));
            assert_eq!(def.show(&serde_json::json!(id.name())), id.label());
        }
    }

    /// What this file answers for every role of every theme, at both depths, is what
    /// `tools/themes.json` holds: the shared table is written from that file, and a table
    /// edited by hand (or a file edited without running `tools/gen_themes.py`) fails here.
    #[test]
    fn the_tables_are_what_themes_json_says() {
        let data: serde_json::Value = serde_json::from_str(include_str!("../../tools/themes.json")).expect("tools/themes.json");
        let roles: Vec<&str> = data["roles"].as_array().unwrap().iter().map(|r| r.as_str().unwrap()).collect();
        assert_eq!(roles, Role::ALL.map(role_name), "the roles of the file are the roles of `Role`, in order");
        let themes = data["themes"].as_array().unwrap();
        assert_eq!(themes.iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(), ThemeId::ALL.map(|t| t.name()), "the same themes in the same order");
        for (j, id) in themes.iter().zip(ThemeId::ALL) {
            let t = id.theme();
            assert_eq!((j["label"].as_str(), j["description"].as_str(), j["kind"].as_str()), (Some(t.label), Some(t.description), Some(t.kind)), "{}", t.name);
            assert!(j["source"].as_str().is_some_and(|s| !s.is_empty()) && j["licence"].as_str().is_some_and(|s| !s.is_empty()), "{}: every palette says where it comes from", t.name);
            assert_eq!(j["roles"].as_object().unwrap().len(), Role::COUNT, "{}", t.name);
            for r in Role::ALL {
                let v = &j["roles"][role_name(r).as_str()];
                let [red, green, blue] = rgb8(t.rgb(r));
                assert_eq!(v["hex"].as_str(), Some(format!("#{red:02x}{green:02x}{blue:02x}").as_str()), "{} {r:?}", t.name);
                assert_eq!(v["idx256"].as_u64(), Some(index_of(t, r) as u64), "{} {r:?}", t.name);
            }
        }
    }

    /// The contrast floors against the page: text and every data hue 4.5 or better, labels
    /// 4.5, placeholders 3, rules 1.8; and text stays readable on the two fills.
    #[test]
    fn contrast_floors_hold_in_every_theme() {
        let hues = [
            Role::Text,
            Role::Accent,
            Role::Focus,
            Role::Busy,
            Role::Good,
            Role::Warn,
            Role::Error,
            Role::Fp32,
            Role::N64,
            Role::Dense,
            Role::Moe,
            Role::Heat1,
            Role::Heat2,
            Role::Heat3,
            Role::Bar,
        ];
        let mut bad: Vec<String> = Vec::new();
        for id in ThemeId::ALL {
            let t = id.theme();
            let page = t.rgb(Role::Surface);
            let mut floor = |what: &str, a: Color, b: Color, min: f64| {
                let c = contrast(a, b);
                if c < min {
                    bad.push(format!("{} {what}: {c:.2} is under {min}", t.name));
                }
            };
            for r in hues {
                floor(&format!("{r:?} on the page"), t.rgb(r), page, 4.5);
            }
            floor("Muted on the page", t.rgb(Role::Muted), page, 4.5);
            floor("Faint on the page", t.rgb(Role::Faint), page, 3.0);
            // the classic rule is the old panel border, darker than the floor: it stays as it
            // was because the classic theme is the screen as it has always been
            if id != ThemeId::named("classic") {
                floor("Rule on the page", t.rgb(Role::Rule), page, 1.8);
            }
            floor("Text on Sel", t.rgb(Role::Text), t.rgb(Role::Sel), 4.5);
            floor("Text on Raised", t.rgb(Role::Text), t.rgb(Role::Raised), 4.5);
            floor("OnPrimary on Accent", t.rgb(Role::OnPrimary), t.rgb(Role::Accent), 4.5);
            // the 256-colour column keeps text readable too
            floor("Text on the page in 256 colours", xterm(index_of(t, Role::Text)), xterm(index_of(t, Role::Surface)), 4.5);
        }
        assert!(bad.is_empty(), "contrast floors:\n{}", bad.join("\n"));
        // the one exception above, measured so that it cannot drift unnoticed
        let c = contrast(ThemeId::named("classic").theme().rgb(Role::Rule), ThemeId::named("classic").theme().rgb(Role::Surface));
        assert!((1.5..1.8).contains(&c), "classic rule contrast {c:.2}");
    }

    /// What a theme is designed against, beyond contrast: the roles keep their meaning only
    /// while they can be told apart. Colour difference is `de`, chromatic distance `dc`.
    /// Every number is a floor that all themes meet; the four palettes that were free to
    /// choose (`FREE`) meet the stricter target written after it.
    ///
    /// - the field: contrast with the page rises raised, sel, rule; neighbours `de` 4 (5)
    /// - the ink: contrast with the page falls text, muted, faint; neighbours `de` 8 (12)
    /// - live: busy is within 50 degrees of focus, or `dc` 8 or less
    /// - the two worlds: n64 against fp32 `dc` 12 (18), `de` 18 (22) and 75 degrees apart;
    ///   each of them `de` 5 (10) from warn, error and accent
    /// - the badges: dense against moe `dc` 8 (10)
    /// - status: good, warn, error pairwise `de` 4.5 (10); red is rationed, so accent, focus,
    ///   busy, good, fp32, n64, dense, moe, heat1 and bar keep `de` 7.5 (10) from error
    /// - heat: heat1 is the step nearest to text and the distance to error falls at every
    ///   step; neighbours `de` 6 (7); each step `de` 6 (8) from text, n64 and fp32; and for
    ///   the free palettes heat1 `de` 12 from text
    ///
    /// The classic theme is not held to these: it is the ten colours the TUI had before there
    /// were roles, so several roles share one colour by design (accent, focus, busy, error
    /// and heat3 are the one crimson). It keeps the contrast floors and the 256-colour groups.
    #[test]
    fn distinctness_rules_hold_in_every_theme() {
        let mut bad: Vec<String> = Vec::new();
        let mut held = 0;
        for id in ThemeId::ALL {
            if id == ThemeId::named("classic") {
                continue;
            }
            held += 1;
            let t = id.theme();
            let free = FREE.contains(&id);
            let c = |r: Role| t.rgb(r);
            let page = c(Role::Surface);
            let mut rule = |what: String, ok: bool, need: String| {
                if !ok {
                    bad.push(format!("{} {what}, need {need}", t.name));
                }
            };
            // at least `floor`, or `target` for a free palette
            let need = |floor: f64, target: f64| if free { target } else { floor };

            // the field
            let cr = [Role::Raised, Role::Sel, Role::Rule].map(|r| contrast(page, c(r)));
            rule(format!("field order raised < sel < rule: {cr:.2?}"), cr[0] < cr[1] && cr[1] < cr[2], "rising contrast with the page".into());
            for (a, b) in [(Role::Surface, Role::Raised), (Role::Raised, Role::Sel), (Role::Sel, Role::Rule)] {
                let (v, n) = (de(c(a), c(b)), need(4.0, 5.0));
                rule(format!("field step {a:?} / {b:?}: dE {v:.1}"), v >= n, format!("{n}"));
            }
            // the ink
            let ci = [Role::Text, Role::Muted, Role::Faint].map(|r| contrast(page, c(r)));
            rule(format!("ink order text > muted > faint: {ci:.1?}"), ci[0] > ci[1] && ci[1] > ci[2], "falling contrast with the page".into());
            for (a, b) in [(Role::Text, Role::Muted), (Role::Muted, Role::Faint)] {
                let (v, n) = (de(c(a), c(b)), need(8.0, 12.0));
                rule(format!("ink step {a:?} / {b:?}: dE {v:.1}"), v >= n, format!("{n}"));
            }
            // live
            let (angle, chroma) = (dhue(c(Role::Focus), c(Role::Busy)), dc(c(Role::Focus), c(Role::Busy)));
            rule(format!("busy in focus's family: {angle:.0} degrees, dC {chroma:.1}"), angle <= 50.0 || chroma <= 8.0, "50 degrees or less, or dC 8 or less".into());
            // the two worlds
            let (n64, fp32) = (c(Role::N64), c(Role::Fp32));
            let (chroma, diff, angle) = (dc(n64, fp32), de(n64, fp32), dhue(n64, fp32));
            let (nc, ne) = (need(12.0, 18.0), need(18.0, 22.0));
            rule(format!("n64 / fp32 different hues: dC {chroma:.1} dE {diff:.1} {angle:.0} degrees"), chroma >= nc && diff >= ne && angle >= 75.0, format!("dC {nc}, dE {ne}, 75 degrees"));
            for a in [Role::N64, Role::Fp32] {
                for b in [Role::Warn, Role::Error, Role::Accent] {
                    let (v, n) = (de(c(a), c(b)), need(5.0, 10.0));
                    rule(format!("{a:?} / {b:?} not confusable: dE {v:.1}"), v >= n, format!("{n}"));
                }
            }
            // the badges
            let (v, n) = (dc(c(Role::Dense), c(Role::Moe)), need(8.0, 10.0));
            rule(format!("dense / moe different hues: dC {v:.1}"), v >= n, format!("{n}"));
            // status, and red is rationed
            for (a, b) in [(Role::Good, Role::Warn), (Role::Warn, Role::Error), (Role::Good, Role::Error)] {
                let (v, n) = (de(c(a), c(b)), need(4.5, 10.0));
                rule(format!("{a:?} / {b:?}: dE {v:.1}"), v >= n, format!("{n}"));
            }
            for r in [Role::Accent, Role::Focus, Role::Busy, Role::Good, Role::Fp32, Role::N64, Role::Dense, Role::Moe, Role::Heat1, Role::Bar] {
                let (v, n) = (de(c(r), c(Role::Error)), need(7.5, 10.0));
                rule(format!("red only for error, {r:?}: dE {v:.1}"), v >= n, format!("{n} from error"));
            }
            // heat
            let heat = [Role::Heat1, Role::Heat2, Role::Heat3];
            let dt = heat.map(|h| de(c(Role::Text), c(h)));
            let dr = heat.map(|h| de(c(Role::Error), c(h)));
            rule(format!("heat1 nearest to text: dE {dt:.1?}"), dt[0] < dt[1] && dt[0] < dt[2], "the first is the smallest".into());
            rule(format!("heat nears error: dE {dr:.1?}"), dr[0] > dr[1] && dr[1] > dr[2], "falling".into());
            for (a, b) in [(Role::Heat1, Role::Heat2), (Role::Heat2, Role::Heat3)] {
                let (v, n) = (de(c(a), c(b)), need(6.0, 7.0));
                rule(format!("heat step {a:?} / {b:?}: dE {v:.1}"), v >= n, format!("{n}"));
            }
            for h in heat {
                for other in [Role::Text, Role::N64, Role::Fp32] {
                    let (v, n) = (de(c(h), c(other)), need(6.0, 8.0));
                    rule(format!("{h:?} apart from {other:?}: dE {v:.1}"), v >= n, format!("{n}"));
                }
            }
            if free {
                rule(format!("heat1 / text: dE {:.1}", dt[0]), dt[0] >= 12.0, "12".into());
            }
        }
        assert_eq!(held, 17, "every theme but classic");
        assert!(bad.is_empty(), "distinctness rules:\n{}", bad.join("\n"));
    }

    /// The measures above give the numbers the themes were designed with: the weakest pairs
    /// of the set, which are what the floors were set from. A wrong coefficient in `oklab`
    /// would still pass most floors; it does not pass these.
    #[test]
    fn the_measures_reproduce_the_design_numbers() {
        let one = |v: f64| format!("{v:.1}");
        let (sd, nord, silver, rp, tn, latte) = (&ThemeId::named("solarized-dark").theme(), &ThemeId::named("nord").theme(), &ThemeId::named("silver").theme(), &ThemeId::named("rose-pine").theme(), &ThemeId::named("tokyo-night").theme(), &ThemeId::named("catppuccin-latte").theme());
        assert_eq!(one(de(sd.rgb(Role::Surface), sd.rgb(Role::Raised))), "4.2", "Solarized's two base tones");
        assert_eq!(one(de(nord.rgb(Role::Warn), nord.rgb(Role::Error))), "4.9", "Nord warn / error");
        assert_eq!(one(de(silver.rgb(Role::Heat2), silver.rgb(Role::Heat3))), "6.3", "silver's last heat step");
        assert_eq!(one(de(silver.rgb(Role::N64), silver.rgb(Role::Warn))), "5.7", "silver n64 / warn");
        assert_eq!(one(de(latte.rgb(Role::Muted), latte.rgb(Role::Faint))), "9.7", "Catppuccin Latte muted / faint");
        assert_eq!(one(dc(rp.rgb(Role::N64), rp.rgb(Role::Fp32))), "13.0", "Rose Pine n64 / fp32");
        assert_eq!(one(dc(tn.rgb(Role::Dense), tn.rgb(Role::Moe))), "9.2", "Tokyo Night dense / moe");
        assert_eq!(format!("{:.0}", dhue(silver.rgb(Role::Focus), silver.rgb(Role::Busy))), "42", "silver busy against focus, in degrees");
        assert_eq!(format!("{:.2}", contrast(Color::Rgb(0, 0, 0), Color::Rgb(255, 255, 255))), "21.00");
        assert_eq!(one(de(Color::Rgb(0, 0, 0), Color::Rgb(255, 255, 255))), "100.0", "black to white is 100");
        assert_eq!(one(dc(Color::Rgb(40, 40, 40), Color::Rgb(200, 200, 200))), "0.0", "two greys differ in lightness only");
    }

    /// In 256 colours the roles that must be told apart are different palette entries.
    /// Nearest-colour matching would merge several of them, which is why every index is
    /// picked by hand; and none is one of the first 16, which a terminal lets its user redefine.
    #[test]
    fn groups_stay_distinct_in_256_colours() {
        let mut bad: Vec<String> = Vec::new();
        for id in ThemeId::ALL {
            let t = id.theme();
            for r in Role::ALL {
                if index_of(t, r) < 16 {
                    bad.push(format!("{} {r:?}: index {}", t.name, index_of(t, r)));
                }
            }
            for group in GROUPS_256 {
                for (i, a) in group.iter().enumerate() {
                    for b in &group[i + 1..] {
                        if index_of(t, *a) == index_of(t, *b) {
                            bad.push(format!("{} {a:?} and {b:?} are both {}", t.name, index_of(t, *a)));
                        }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "256 colours:\n{}", bad.join("\n"));
    }

    /// The classic theme holds the ten colours the app had before it had themes, and with
    /// it active in 24-bit `fg` is that colour on the classic page; `heat` steps at the
    /// thresholds the log-probability colouring always had.
    #[test]
    fn classic_is_the_ten_colours_the_app_had() {
        let c = |r| ThemeId::named("classic").theme().rgb(r);
        assert_eq!(c(Role::Surface), Color::Rgb(0x0b, 0x08, 0x0c));
        assert_eq!(c(Role::Accent), Color::Rgb(0xe0, 0x3e, 0x44));
        assert_eq!(c(Role::Rule), Color::Rgb(0x5e, 0x1c, 0x22));
        assert_eq!(c(Role::Fp32), Color::Rgb(0x8c, 0xd4, 0xff));
        assert_eq!(c(Role::Faint), Color::Rgb(0x52, 0x7c, 0x98));
        assert_eq!(c(Role::N64), Color::Rgb(0xdf, 0xa8, 0x60));
        assert_eq!(c(Role::Sel), Color::Rgb(0x7a, 0x5c, 0x34));
        assert_eq!(c(Role::Text), Color::Rgb(0xfa, 0xf4, 0xf0));
        assert_eq!(c(Role::Muted), Color::Rgb(0x8c, 0x84, 0x88));
        assert_eq!(c(Role::Raised), Color::Rgb(0x2c, 0x22, 0x30));
        assert_eq!(active(), (ThemeId::named("classic"), Depth::True), "a thread starts on the default theme in 24-bit");
        for r in Role::ALL {
            assert_eq!(fg(r), Style::default().fg(c(r)).bg(c(Role::Surface)), "{r:?}");
            assert_eq!(color(r), c(r));
        }
        for lp in [0.0f32, -0.69, -0.7, -0.71, -2.29, -2.3, -2.31, -4.59, -4.6, -4.61, -20.0] {
            let step = if lp > -0.7 {
                Role::Text
            } else if lp > -2.3 {
                Role::Heat1
            } else if lp > -4.6 {
                Role::Heat2
            } else {
                Role::Heat3
            };
            assert_eq!(heat(lp), step, "log-prob {lp}");
            // in classic the four steps are ivory, blue, amber, crimson
            assert_eq!(c(heat(lp)), c([Role::Text, Role::Fp32, Role::N64, Role::Accent][[Role::Text, Role::Heat1, Role::Heat2, Role::Heat3].iter().position(|r| *r == step).unwrap()]), "log-prob {lp}");
        }
    }

    /// 256 colours draws each role's palette entry; without colour nothing is coloured and
    /// every distinction has an attribute.
    #[test]
    fn depths_fall_back_as_designed() {
        assert_eq!(Depth::from_env(Some(""), Some("truecolor")), Depth::None, "NO_COLOR set to anything wins");
        assert_eq!(Depth::from_env(None, Some("truecolor")), Depth::True);
        assert_eq!(Depth::from_env(None, Some("24bit")), Depth::True);
        assert_eq!(Depth::from_env(None, Some("yes")), Depth::Indexed);
        assert_eq!(Depth::from_env(None, None), Depth::Indexed);
        for id in ThemeId::ALL {
            let t = id.theme();
            activate(id, Depth::Indexed);
            assert_eq!(active(), (id, Depth::Indexed));
            assert_eq!(fg(Role::N64), Style::default().fg(t.indexed(Role::N64)).bg(t.indexed(Role::Surface)), "{}", t.name);
            assert_eq!(on(Role::Text, Role::Sel).bg, Some(t.indexed(Role::Sel)));
            activate(id, Depth::True);
            assert_eq!(on(Role::OnPrimary, Role::Accent), Style::default().fg(t.rgb(Role::OnPrimary)).bg(t.rgb(Role::Accent)));
            activate(id, Depth::None);
            let plain = Style::default().fg(Color::Reset).bg(Color::Reset);
            assert_eq!(fg(Role::Text), plain);
            assert_eq!(fg(Role::Muted), plain.add_modifier(Modifier::DIM));
            assert_eq!(fg(Role::Faint), plain.add_modifier(Modifier::DIM));
            assert_eq!(fg(Role::Focus), plain.add_modifier(Modifier::BOLD));
            assert_eq!(fg(Role::Accent), plain.add_modifier(Modifier::BOLD));
            assert_eq!(fg(Role::Warn), plain.add_modifier(Modifier::BOLD));
            assert_eq!(fg(Role::Error), plain.add_modifier(Modifier::BOLD));
            assert_eq!(on(Role::Text, Role::Sel), plain.add_modifier(Modifier::REVERSED));
            assert_eq!(on(Role::OnPrimary, Role::Accent), plain.add_modifier(Modifier::REVERSED));
            assert_eq!(on(Role::Text, Role::Raised), plain, "a raised bar is told by its place, not by an attribute");
            // the four heat steps stay four
            let steps = [fg(heat(0.0)), fg(heat(-1.0)), fg(heat(-3.0)), fg(heat(-9.0))];
            assert_eq!(steps, [plain, plain.add_modifier(Modifier::UNDERLINED), plain.add_modifier(Modifier::BOLD | Modifier::UNDERLINED), plain.add_modifier(Modifier::REVERSED)]);
            assert_eq!(color(Role::Rule), Color::Reset);
        }
        activate(DEFAULT, Depth::True);
    }

    /// With `NO_COLOR` no theme puts a colour anywhere: every role on every background is
    /// the terminal's own two colours and attributes, and the attributes are the same
    /// whichever theme is chosen, so the choice of theme cannot change such a screen.
    #[test]
    fn no_colour_is_attributes_only_in_every_theme() {
        assert_eq!(Depth::from_env(Some("1"), None), Depth::None);
        activate(DEFAULT, Depth::None);
        let reference: Vec<Style> = Role::ALL.iter().flat_map(|r| Role::ALL.iter().map(|bg| on(*r, *bg))).collect();
        for id in ThemeId::ALL {
            activate(id, Depth::None);
            let mut styles = Vec::new();
            for r in Role::ALL {
                assert_eq!(color(r), Color::Reset, "{} {r:?}", id.name());
                assert_eq!(fg(r), on(r, Role::Surface));
                for bg in Role::ALL {
                    let s = on(r, bg);
                    assert_eq!((s.fg, s.bg, s.underline_color), (Some(Color::Reset), Some(Color::Reset), None), "{} {r:?} on {bg:?}", id.name());
                    assert_eq!(s.sub_modifier, Modifier::empty());
                    styles.push(s);
                }
            }
            assert_eq!(styles, reference, "{}", id.name());
        }
        activate(DEFAULT, Depth::True);
    }
}
