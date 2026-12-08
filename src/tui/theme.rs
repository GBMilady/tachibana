//! Colours as roles. Drawing code never names a hue: it asks for a role (`fg(Role::Muted)`,
//! `on(Role::Text, Role::Sel)`) and the active theme answers. A theme is one table: for every
//! role a 24-bit value and a hand-picked index of the 256-colour palette.
//!
//! Three colour depths: 24-bit, 256 colours, and none (`NO_COLOR`), where every role is drawn
//! with attributes only so that nothing is told by colour alone.
//!
//! The active theme and depth are per thread: the TUI draws on one thread, and `ui::draw`
//! activates the app's own (`App::theme`, `App::depth`) at the start of every frame. A thread
//! that never activated anything draws `DEFAULT` in 24-bit.
//!
//! The themes are data: `tools/themes.json` holds every theme's name, label, description and
//! role values, and `tools/gen_themes.py` writes the `ThemeId` enum and the tables below from
//! it (the block between the two marker lines; never edited by hand). Adding a theme: one
//! entry in that file, run the script, and add the name to the choices of the `display.theme`
//! setting in `src/settings.rs` (`gen_themes.py --settings` prints the list). The tests below
//! fail when the tables, the file and the setting disagree, and hold every theme to the
//! contrast floors and the distinctness rules a theme is designed against.

use ratatui::style::{Color, Modifier, Style};
use std::cell::Cell;

/// What a colour is for. The order is the order of every theme's table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// The page.
    Surface,
    /// Bars and floating surfaces; the cursor row of a list that does not have the focus.
    Raised,
    /// The cursor row or item of whatever has the keyboard focus. A background.
    Sel,
    /// Rules, column rules, scrollbar tracks, the empty part of a bar.
    Rule,
    /// Values and content.
    Text,
    /// Labels and units.
    Muted,
    /// Placeholders, unavailable items, key caps in menus.
    Faint,
    /// The wordmark, the rule under the active tab, the fill of the primary button.
    Accent,
    /// The caret and title of the focused section, the text cursor.
    Focus,
    /// The lamp while a job runs, the streaming cursor.
    Busy,
    /// A passed gate, a flag marked good, the best row.
    Good,
    /// A warning (always with `!`).
    Warn,
    /// A refusal or an error (always with `×`).
    Error,
    /// The word FP32 and anything measured in float.
    Fp32,
    /// The word N64-QAT and anything that belongs to the console.
    N64,
    /// The Dense badge of a model.
    Dense,
    /// The MoE badge of a model.
    Moe,
    /// Log-probability colouring: p from 0.1 to 0.5.
    Heat1,
    /// Log-probability colouring: p from 0.01 to 0.1.
    Heat2,
    /// Log-probability colouring: p below 0.01.
    Heat3,
    /// The filled part of a data bar or a progress bar.
    Bar,
    /// Text on the primary button.
    OnPrimary,
}

impl Role {
    pub const COUNT: usize = 22;
    /// Every role, in declaration order (the tests walk it).
    #[cfg(test)]
    pub const ALL: [Role; Role::COUNT] = [
        Role::Surface,
        Role::Raised,
        Role::Sel,
        Role::Rule,
        Role::Text,
        Role::Muted,
        Role::Faint,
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
        Role::OnPrimary,
    ];
}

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

impl ThemeId {
    /// What the "Theme" setting stores: lower-case words joined by hyphens.
    pub const fn name(self) -> &'static str {
        self.theme().name
    }

    /// The name as a list shows it.
    #[cfg(test)]
    pub const fn label(self) -> &'static str {
        self.theme().label
    }

    /// One sentence about the theme.
    pub const fn about(self) -> &'static str {
        self.theme().about
    }

    /// A light page: dark text on a pale field.
    #[cfg(test)]
    pub const fn light(self) -> bool {
        self.theme().light
    }

    /// The theme of a name, whatever its case; `None` for a name that is not a theme.
    pub fn from_name(name: &str) -> Option<ThemeId> {
        ThemeId::ALL.into_iter().find(|t| t.name().eq_ignore_ascii_case(name))
    }
}

/// The theme a thread draws with until it activates another. The app activates its own at
/// the start of every frame (`App::theme`, from the `display.theme` setting, whose default
/// is `copland`): this is only what a thread that never drew a frame answers with.
pub const DEFAULT: ThemeId = ThemeId::Classic;

/// One role of one theme: the 24-bit value (`0xRRGGBB`) and the 256-colour index.
type Ink = (u32, u8);

/// One theme: a value for every role.
pub struct Theme {
    pub name: &'static str,
    /// The name as a list shows it (the View menu's theme list; the settings table has the
    /// same labels as the choices of `display.theme`, and a test keeps the two equal).
    pub label: &'static str,
    /// One sentence for the settings list.
    pub about: &'static str,
    /// A light page: dark text on a pale field.
    #[allow(dead_code)] // data of the theme pack, checked against the page's luminance by a test
    pub light: bool,
    /// In the order of `Role`.
    roles: [Ink; Role::COUNT],
}

impl Theme {
    /// `"light"` or `"dark"`, as `tools/themes.json` says it.
    #[cfg(test)]
    pub const fn kind(&self) -> &'static str {
        if self.light {
            "light"
        } else {
            "dark"
        }
    }

    /// The 24-bit colour of a role.
    pub const fn rgb(&self, r: Role) -> Color {
        let v = self.roles[r as usize].0;
        Color::Rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
    }

    /// The 256-colour palette entry of a role.
    pub const fn indexed(&self, r: Role) -> Color {
        Color::Indexed(self.roles[r as usize].1)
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

// ---- generated by tools/gen_themes.py from tools/themes.json: do not edit by hand ----

/// The themes, in the order a list shows them: the project's own first, then the community
/// palettes, then four more of the project's. `name` is what the "Theme" setting stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeId {
    Copland,
    Night,
    Silver,
    /// The colours the TUI has always had.
    #[default]
    Classic,
    Dracula,
    CatppuccinMocha,
    CatppuccinLatte,
    SolarizedDark,
    SolarizedLight,
    Nord,
    GruvboxDark,
    GruvboxLight,
    TokyoNight,
    RosePine,
    Minimal,
    Cyberpunk,
    Ocean,
    Retro,
}

impl ThemeId {
    /// Every theme, in display order.
    pub const ALL: [ThemeId; 18] = [
        ThemeId::Copland,
        ThemeId::Night,
        ThemeId::Silver,
        ThemeId::Classic,
        ThemeId::Dracula,
        ThemeId::CatppuccinMocha,
        ThemeId::CatppuccinLatte,
        ThemeId::SolarizedDark,
        ThemeId::SolarizedLight,
        ThemeId::Nord,
        ThemeId::GruvboxDark,
        ThemeId::GruvboxLight,
        ThemeId::TokyoNight,
        ThemeId::RosePine,
        ThemeId::Minimal,
        ThemeId::Cyberpunk,
        ThemeId::Ocean,
        ThemeId::Retro,
    ];

    pub const fn theme(self) -> &'static Theme {
        match self {
            ThemeId::Copland => &COPLAND,
            ThemeId::Night => &NIGHT,
            ThemeId::Silver => &SILVER,
            ThemeId::Classic => &CLASSIC,
            ThemeId::Dracula => &DRACULA,
            ThemeId::CatppuccinMocha => &CATPPUCCIN_MOCHA,
            ThemeId::CatppuccinLatte => &CATPPUCCIN_LATTE,
            ThemeId::SolarizedDark => &SOLARIZED_DARK,
            ThemeId::SolarizedLight => &SOLARIZED_LIGHT,
            ThemeId::Nord => &NORD,
            ThemeId::GruvboxDark => &GRUVBOX_DARK,
            ThemeId::GruvboxLight => &GRUVBOX_LIGHT,
            ThemeId::TokyoNight => &TOKYO_NIGHT,
            ThemeId::RosePine => &ROSE_PINE,
            ThemeId::Minimal => &MINIMAL,
            ThemeId::Cyberpunk => &CYBERPUNK,
            ThemeId::Ocean => &OCEAN,
            ThemeId::Retro => &RETRO,
        }
    }
}

/// The default: a sapphire-blue field with ice-blue ink, a cyan accent, amber for the console and lilac for the float reference.
pub const COPLAND: Theme = Theme {
    name: "copland",
    label: "Copland",
    about: "The default: a sapphire-blue field with ice-blue ink, a cyan accent, amber for the console and lilac for the float reference.",
    light: false,
    roles: [
        (0x081548, 17),  // surface
        (0x12245c, 18),  // raised
        (0x1d3a8c, 25),  // sel
        (0x33479a, 61),  // rule
        (0xd6e6ff, 189), // text
        (0x8ba0d6, 110), // muted
        (0x5a70b4, 60),  // faint
        (0x5ff5ff, 87),  // accent
        (0x5ff5ff, 87),  // focus
        (0x2ce5ff, 45),  // busy
        (0x5ad884, 78),  // good
        (0xff8a4c, 209), // warn
        (0xff4d63, 203), // error
        (0xa9b6f4, 147), // fp32
        (0xe69c2c, 178), // n64
        (0x7ec4ff, 117), // dense
        (0x48f0d8, 86),  // moe
        (0xb98cff, 141), // heat1
        (0xe87ab0, 175), // heat2
        (0xff4d94, 204), // heat3
        (0x7ec4ff, 117), // bar
        (0x081548, 17),  // onprimary
    ],
};

/// The default theme's hues on a near-black field, for a dim room or an OLED panel.
pub const NIGHT: Theme = Theme {
    name: "night",
    label: "Night",
    about: "The default theme's hues on a near-black field, for a dim room or an OLED panel.",
    light: false,
    roles: [
        (0x060a1c, 233), // surface
        (0x101736, 235), // raised
        (0x1a2a66, 18),  // sel
        (0x2c3a78, 60),  // rule
        (0xd2def5, 189), // text
        (0x8291be, 103), // muted
        (0x55639a, 60),  // faint
        (0x5ff5ff, 87),  // accent
        (0x5ff5ff, 87),  // focus
        (0x2ce5ff, 45),  // busy
        (0x5ad884, 78),  // good
        (0xff8a4c, 209), // warn
        (0xff4d63, 203), // error
        (0xa9b6f4, 147), // fp32
        (0xe69c2c, 178), // n64
        (0x7ec4ff, 117), // dense
        (0x48f0d8, 86),  // moe
        (0xb98cff, 141), // heat1
        (0xe87ab0, 175), // heat2
        (0xff4d94, 204), // heat3
        (0x7ec4ff, 117), // bar
        (0x060a1c, 233), // onprimary
    ],
};

/// A light theme: a cool silver-grey field with navy ink and darkened data hues.
pub const SILVER: Theme = Theme {
    name: "silver",
    label: "Silver",
    about: "A light theme: a cool silver-grey field with navy ink and darkened data hues.",
    light: true,
    roles: [
        (0xd8dadf, 253), // surface
        (0xc3c7d0, 251), // raised
        (0xaab5e8, 146), // sel
        (0x8a92a4, 245), // rule
        (0x0e1638, 234), // text
        (0x3d4862, 239), // muted
        (0x6b7590, 243), // faint
        (0x1e2b6b, 18),  // accent
        (0x1e2b6b, 18),  // focus
        (0x075c78, 24),  // busy
        (0x17602f, 22),  // good
        (0x8f3a06, 94),  // warn
        (0xa80d24, 124), // error
        (0x2c3aa0, 25),  // fp32
        (0x744400, 94),  // n64
        (0x1f4f8c, 24),  // dense
        (0x0a6257, 23),  // moe
        (0x4a2bc0, 55),  // heat1
        (0x96205f, 89),  // heat2
        (0xb30f52, 125), // heat3
        (0x3d4f9c, 61),  // bar
        (0xe8eaf0, 255), // onprimary
    ],
};

/// The original look: a near-black field with ivory ink, crimson for what is live or wrong, amber for the console and cold blue for the float reference.
pub const CLASSIC: Theme = Theme {
    name: "classic",
    label: "Classic",
    about: "The original look: a near-black field with ivory ink, crimson for what is live or wrong, amber for the console and cold blue for the float reference.",
    light: false,
    roles: [
        (0x0b080c, 232), // surface
        (0x2c2230, 235), // raised
        (0x7a5c34, 94),  // sel
        (0x5e1c22, 52),  // rule
        (0xfaf4f0, 255), // text
        (0x8c8488, 245), // muted
        (0x527c98, 67),  // faint
        (0xe03e44, 167), // accent
        (0xe03e44, 167), // focus
        (0xe03e44, 167), // busy
        (0x8cd4ff, 117), // good
        (0xdfa860, 179), // warn
        (0xe03e44, 167), // error
        (0x8cd4ff, 117), // fp32
        (0xdfa860, 179), // n64
        (0x8cd4ff, 117), // dense
        (0xdfa860, 179), // moe
        (0x8cd4ff, 117), // heat1
        (0xdfa860, 179), // heat2
        (0xe03e44, 167), // heat3
        (0x8cd4ff, 117), // bar
        (0x0b080c, 232), // onprimary
    ],
};

/// The Dracula palette: a slate-violet field with a cyan accent, orange for the console and purple for the float reference.
/// Colours of the Dracula Theme palette (MIT (Dracula Theme)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const DRACULA: Theme = Theme {
    name: "dracula",
    label: "Dracula",
    about: "The Dracula palette: a slate-violet field with a cyan accent, orange for the console and purple for the float reference.",
    light: false,
    roles: [
        (0x282a36, 235), // surface
        (0x343746, 237), // raised
        (0x44475a, 238), // sel
        (0x4d587b, 60),  // rule
        (0xf8f8f2, 231), // text
        (0xa2adc8, 146), // muted
        (0x6272a4, 67),  // faint
        (0x8be9fd, 117), // accent
        (0x8be9fd, 117), // focus
        (0x8be9fd, 117), // busy
        (0x50fa7b, 48),  // good
        (0xf1fa8c, 228), // warn
        (0xff5555, 203), // error
        (0xbd93f9, 141), // fp32
        (0xffb86c, 215), // n64
        (0x8192c6, 104), // dense
        (0x4bb669, 71),  // moe
        (0xffc1de, 218), // heat1
        (0xff79c6, 212), // heat2
        (0xff5555, 203), // heat3
        (0x8192c6, 104), // bar
        (0x282a36, 235), // onprimary
    ],
};

/// Catppuccin's darkest flavour: a soft indigo-grey field with pastel hues and mauve as the accent.
/// Colours of the Catppuccin palette (MIT (Catppuccin)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const CATPPUCCIN_MOCHA: Theme = Theme {
    name: "catppuccin-mocha",
    label: "Catppuccin Mocha",
    about: "Catppuccin's darkest flavour: a soft indigo-grey field with pastel hues and mauve as the accent.",
    light: false,
    roles: [
        (0x1e1e2e, 234), // surface
        (0x313244, 236), // raised
        (0x45475a, 238), // sel
        (0x585b70, 59),  // rule
        (0xcdd6f4, 189), // text
        (0x9399b2, 247), // muted
        (0x6c7086, 243), // faint
        (0xcba6f7, 183), // accent
        (0xcba6f7, 183), // focus
        (0xcba6f7, 183), // busy
        (0xa6e3a1, 150), // good
        (0xf9e2af, 223), // warn
        (0xf38ba8, 211), // error
        (0x89b4fa, 111), // fp32
        (0xfab387, 216), // n64
        (0xb4befe, 147), // dense
        (0x94e2d5, 116), // moe
        (0xf5c2e7, 225), // heat1
        (0xf5a7c7, 218), // heat2
        (0xf38ba8, 211), // heat3
        (0x74c7ec, 81),  // bar
        (0x1e1e2e, 234), // onprimary
    ],
};

/// Catppuccin's light flavour: a pale grey-blue field with slate ink; the hues are darkened until they read as text.
/// Colours of the Catppuccin palette (MIT (Catppuccin)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const CATPPUCCIN_LATTE: Theme = Theme {
    name: "catppuccin-latte",
    label: "Catppuccin Latte",
    about: "Catppuccin's light flavour: a pale grey-blue field with slate ink; the hues are darkened until they read as text.",
    light: true,
    roles: [
        (0xeff1f5, 255), // surface
        (0xdce0e8, 254), // raised
        (0xccd0da, 252), // sel
        (0xacb0be, 145), // rule
        (0x4c4f69, 239), // text
        (0x686b81, 242), // muted
        (0x85889a, 244), // faint
        (0x8839ef, 93),  // accent
        (0x8839ef, 93),  // focus
        (0x8839ef, 93),  // busy
        (0x207d00, 22),  // good
        (0x9b5f00, 94),  // warn
        (0xd20f39, 160), // error
        (0x1961f0, 26),  // fp32
        (0xbc4600, 130), // n64
        (0x5161d4, 62),  // dense
        (0x00787f, 23),  // moe
        (0xb04095, 126), // heat1
        (0xc1336b, 125), // heat2
        (0xd20f39, 160), // heat3
        (0x007789, 24),  // bar
        (0xeff1f5, 255), // onprimary
    ],
};

/// Solarized on its dark teal base, with the accent colours lifted until they read as text.
/// Colours of the Solarized palette (MIT (Ethan Schoonover)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const SOLARIZED_DARK: Theme = Theme {
    name: "solarized-dark",
    label: "Solarized Dark",
    about: "Solarized on its dark teal base, with the accent colours lifted until they read as text.",
    light: false,
    roles: [
        (0x002b36, 234), // surface
        (0x073642, 235), // raised
        (0x234651, 237), // sel
        (0x586e75, 242), // rule
        (0xeee8d5, 254), // text
        (0x93a1a1, 247), // muted
        (0x657b83, 243), // faint
        (0x3395dd, 33),  // accent
        (0x3395dd, 33),  // focus
        (0x3395dd, 33),  // busy
        (0x859900, 106), // good
        (0xe96737, 202), // warn
        (0xfb534a, 203), // error
        (0x8188dd, 104), // fp32
        (0xb58900, 136), // n64
        (0x3395dd, 33),  // dense
        (0x2aa198, 37),  // moe
        (0xf6a3b8, 217), // heat1
        (0xf1549b, 205), // heat2
        (0xfb534a, 203), // heat3
        (0x2aa198, 37),  // bar
        (0x002b36, 234), // onprimary
    ],
};

/// Solarized on its cream base, with the accent colours darkened until they read as text.
/// Colours of the Solarized palette (MIT (Ethan Schoonover)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const SOLARIZED_LIGHT: Theme = Theme {
    name: "solarized-light",
    label: "Solarized Light",
    about: "Solarized on its cream base, with the accent colours darkened until they read as text.",
    light: true,
    roles: [
        (0xfdf6e3, 230), // surface
        (0xeee8d5, 254), // raised
        (0xd2d2c5, 252), // sel
        (0x93a1a1, 247), // rule
        (0x073642, 236), // text
        (0x586e75, 242), // muted
        (0x7e8f91, 245), // faint
        (0x0074b8, 25),  // accent
        (0x0074b8, 25),  // focus
        (0x0074b8, 25),  // busy
        (0x677700, 58),  // good
        (0xc5450c, 130), // warn
        (0xd52a29, 160), // error
        (0x6468ba, 61),  // fp32
        (0x8d6a00, 94),  // n64
        (0x0074b8, 25),  // dense
        (0x007d76, 23),  // moe
        (0x723e5e, 89),  // heat1
        (0xcb2d7b, 162), // heat2
        (0xd52a29, 160), // heat3
        (0x007d76, 23),  // bar
        (0xfdf6e3, 230), // onprimary
    ],
};

/// Nord: a Polar Night field, Frost blues for the accent and the float reference, Aurora colours for status and the console.
/// Colours of the Nord palette (MIT (Sven Greb)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const NORD: Theme = Theme {
    name: "nord",
    label: "Nord",
    about: "Nord: a Polar Night field, Frost blues for the accent and the float reference, Aurora colours for status and the console.",
    light: false,
    roles: [
        (0x2e3440, 236), // surface
        (0x3b4252, 238), // raised
        (0x4c566a, 240), // sel
        (0x6d7688, 243), // rule
        (0xd8dee9, 253), // text
        (0x979eaa, 247), // muted
        (0x797f8b, 244), // faint
        (0x88c0d0, 116), // accent
        (0x88c0d0, 116), // focus
        (0x88c0d0, 116), // busy
        (0xa3be8c, 144), // good
        (0xd48b74, 173), // warn
        (0xe28189, 210), // error
        (0x81a1c1, 110), // fp32
        (0xebcb8b, 222), // n64
        (0xb892b1, 139), // dense
        (0x8fbcbb, 109), // moe
        (0xe0bac2, 181), // heat1
        (0xe29ea5, 174), // heat2
        (0xe28189, 210), // heat3
        (0x7ba0cc, 74),  // bar
        (0x2e3440, 236), // onprimary
    ],
};

/// Gruvbox dark at medium contrast: a warm charcoal field with cream ink and an orange accent.
/// Colours of the Gruvbox palette (MIT/X11 (morhetz)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const GRUVBOX_DARK: Theme = Theme {
    name: "gruvbox-dark",
    label: "Gruvbox Dark",
    about: "Gruvbox dark at medium contrast: a warm charcoal field with cream ink and an orange accent.",
    light: false,
    roles: [
        (0x282828, 235), // surface
        (0x3c3836, 237), // raised
        (0x504945, 239), // sel
        (0x665c54, 59),  // rule
        (0xebdbb2, 223), // text
        (0xa89984, 247), // muted
        (0x7c6f64, 243), // faint
        (0xfe8019, 208), // accent
        (0xfe8019, 208), // focus
        (0xfe8019, 208), // busy
        (0xb8bb26, 142), // good
        (0xfe8019, 208), // warn
        (0xff543e, 203), // error
        (0x83a598, 109), // fp32
        (0xfabd2f, 214), // n64
        (0xd3869b, 175), // dense
        (0x8ec07c, 107), // moe
        (0xe0b1a7, 181), // heat1
        (0xd3869b, 175), // heat2
        (0xff543e, 203), // heat3
        (0x83a598, 109), // bar
        (0x282828, 235), // onprimary
    ],
};

/// Gruvbox light at medium contrast: a cream field with dark brown ink and an orange accent.
/// Colours of the Gruvbox palette (MIT/X11 (morhetz)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const GRUVBOX_LIGHT: Theme = Theme {
    name: "gruvbox-light",
    label: "Gruvbox Light",
    about: "Gruvbox light at medium contrast: a cream field with dark brown ink and an orange accent.",
    light: true,
    roles: [
        (0xfbf1c7, 230), // surface
        (0xebdbb2, 223), // raised
        (0xd5c4a1, 187), // sel
        (0xa89984, 247), // rule
        (0x3c3836, 237), // text
        (0x665c54, 59),  // muted
        (0x928374, 102), // faint
        (0xaf3a03, 130), // accent
        (0xaf3a03, 130), // focus
        (0xaf3a03, 130), // busy
        (0x746f03, 64),  // good
        (0xaf3a03, 130), // warn
        (0x9d0006, 124), // error
        (0x076678, 24),  // fp32
        (0x986000, 94),  // n64
        (0x8f3f71, 96),  // dense
        (0x3e7755, 29),  // moe
        (0x653e53, 53),  // heat1
        (0x8f3f71, 96),  // heat2
        (0x9d0006, 124), // heat3
        (0x076678, 24),  // bar
        (0xfbf1c7, 230), // onprimary
    ],
};

/// Tokyo Night in its darker Night variant: an ink-blue field with a blue accent, sand yellow for the console and purple for the float reference.
/// Colours of the Tokyo Night palette (MIT (Enkia)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const TOKYO_NIGHT: Theme = Theme {
    name: "tokyo-night",
    label: "Tokyo Night",
    about: "Tokyo Night in its darker Night variant: an ink-blue field with a blue accent, sand yellow for the console and purple for the float reference.",
    light: false,
    roles: [
        (0x1a1b26, 234), // surface
        (0x24283b, 235), // raised
        (0x2f3852, 237), // sel
        (0x414868, 239), // rule
        (0xc0caf5, 153), // text
        (0x9aa5ce, 110), // muted
        (0x5e6792, 61),  // faint
        (0x7aa2f7, 75),  // accent
        (0x7aa2f7, 75),  // focus
        (0x7aa2f7, 75),  // busy
        (0x9ece6a, 114), // good
        (0xff9e64, 215), // warn
        (0xf7768e, 204), // error
        (0xbb9af7, 147), // fp32
        (0xe0af68, 179), // n64
        (0x7dcfff, 117), // dense
        (0x73daca, 80),  // moe
        (0xdcaccc, 182), // heat1
        (0xeb92ad, 211), // heat2
        (0xf7768e, 204), // heat3
        (0x6684c4, 68),  // bar
        (0x1a1b26, 234), // onprimary
    ],
};

/// The main Rose Pine variant: a dusky aubergine field with soft ink, iris as the accent, rose for the console and pine for the float reference.
/// Colours of the Rose Pine palette (MIT (Rose Pine)); which colour plays which role, the in-between
/// steps and the lightness adjustments are tachibana's.
pub const ROSE_PINE: Theme = Theme {
    name: "rose-pine",
    label: "Rose Pine",
    about: "The main Rose Pine variant: a dusky aubergine field with soft ink, iris as the accent, rose for the console and pine for the float reference.",
    light: false,
    roles: [
        (0x191724, 234), // surface
        (0x26233a, 235), // raised
        (0x403d52, 238), // sel
        (0x524f67, 239), // rule
        (0xe0def4, 189), // text
        (0x908caa, 103), // muted
        (0x6e6a86, 61),  // faint
        (0xc4a7e7, 147), // accent
        (0xc4a7e7, 147), // focus
        (0xc4a7e7, 147), // busy
        (0x9ccfd8, 116), // good
        (0xf6c177, 215), // warn
        (0xeb6f92, 204), // error
        (0x498ba7, 67),  // fp32
        (0xebbcba, 217), // n64
        (0x957fb1, 139), // dense
        (0x9ccfd8, 116), // moe
        (0xcfbded, 182), // heat1
        (0xda8dbd, 175), // heat2
        (0xeb6f92, 204), // heat3
        (0x498ba7, 67),  // bar
        (0x191724, 234), // onprimary
    ],
};

/// Neutral greys with a single blue accent; the data hues are kept soft so the screen stays close to monochrome.
pub const MINIMAL: Theme = Theme {
    name: "minimal",
    label: "Minimal",
    about: "Neutral greys with a single blue accent; the data hues are kept soft so the screen stays close to monochrome.",
    light: false,
    roles: [
        (0x18181b, 234), // surface
        (0x26262b, 235), // raised
        (0x34343c, 236), // sel
        (0x4e4e58, 239), // rule
        (0xe6e6ea, 254), // text
        (0xa3a3ad, 248), // muted
        (0x74747f, 243), // faint
        (0x6aa5f8, 75),  // accent
        (0x6aa5f8, 75),  // focus
        (0x8fbcfa, 111), // busy
        (0x8cc59a, 115), // good
        (0xe9955a, 209), // warn
        (0xe95f70, 167), // error
        (0xbda4ea, 147), // fp32
        (0xd9bf55, 179), // n64
        (0x86aee6, 110), // dense
        (0x6fcdb5, 79),  // moe
        (0xe6a9bf, 182), // heat1
        (0xec8499, 210), // heat2
        (0xf45d7c, 204), // heat3
        (0x9a9aa6, 247), // bar
        (0x18181b, 234), // onprimary
    ],
};

/// Deep blue-black with a magenta accent and cyan for focus and live things; acid yellow marks the console.
pub const CYBERPUNK: Theme = Theme {
    name: "cyberpunk",
    label: "Cyberpunk",
    about: "Deep blue-black with a magenta accent and cyan for focus and live things; acid yellow marks the console.",
    light: false,
    roles: [
        (0x0a0b1c, 233), // surface
        (0x141733, 234), // raised
        (0x262a63, 18),  // sel
        (0x3d3f8a, 60),  // rule
        (0xdadcff, 189), // text
        (0x9196cf, 104), // muted
        (0x636aa6, 61),  // faint
        (0xee5fd0, 206), // accent
        (0x45e3f0, 80),  // focus
        (0x45e3f0, 80),  // busy
        (0x62e89a, 78),  // good
        (0xff9d47, 215), // warn
        (0xff4f64, 203), // error
        (0x7ab8ff, 111), // fp32
        (0xf5d74a, 221), // n64
        (0x5b8cff, 69),  // dense
        (0x3fe0bd, 79),  // moe
        (0xb3a1ff, 147), // heat1
        (0xc77bff, 177), // heat2
        (0xff5a8a, 204), // heat3
        (0x6377d8, 68),  // bar
        (0x0a0b1c, 233), // onprimary
    ],
};

/// A deep sea-blue field with pale blue ink and a seafoam accent; sand and coral carry the warm data.
pub const OCEAN: Theme = Theme {
    name: "ocean",
    label: "Ocean",
    about: "A deep sea-blue field with pale blue ink and a seafoam accent; sand and coral carry the warm data.",
    light: false,
    roles: [
        (0x102a3a, 235), // surface
        (0x18384c, 236), // raised
        (0x214c64, 238), // sel
        (0x3a6a80, 24),  // rule
        (0xd8eaf0, 254), // text
        (0x93b5c4, 109), // muted
        (0x6289a0, 67),  // faint
        (0x7fe3c6, 115), // accent
        (0x7fe3c6, 115), // focus
        (0x5fd9d2, 80),  // busy
        (0xa4d672, 149), // good
        (0xf59c5e, 209), // warn
        (0xf27383, 210), // error
        (0xa7b4f7, 147), // fp32
        (0xe6d06c, 186), // n64
        (0x6fb2f5, 75),  // dense
        (0x52d2c0, 79),  // moe
        (0xd9a2de, 182), // heat1
        (0xea88b4, 175), // heat2
        (0xf45f8a, 204), // heat3
        (0x6fa8d6, 74),  // bar
        (0x102a3a, 235), // onprimary
    ],
};

/// An amber phosphor terminal: brown-black field and amber ink in three strengths, with tinted phosphors for the data.
pub const RETRO: Theme = Theme {
    name: "retro",
    label: "Retro",
    about: "An amber phosphor terminal: brown-black field and amber ink in three strengths, with tinted phosphors for the data.",
    light: false,
    roles: [
        (0x170f04, 233), // surface
        (0x2a1c0a, 234), // raised
        (0x3d2a10, 236), // sel
        (0x5e4318, 58),  // rule
        (0xf2ab3c, 214), // text
        (0xb57d2a, 136), // muted
        (0x80581d, 94),  // faint
        (0xffe6a3, 222), // accent
        (0xffe6a3, 222), // focus
        (0xfff4d0, 230), // busy
        (0x8fd67a, 114), // good
        (0xff8f42, 208), // warn
        (0xff5f52, 203), // error
        (0x93bff0, 110), // fp32
        (0xbfe05a, 149), // n64
        (0xb4a8f0, 147), // dense
        (0x7fd4c4, 116), // moe
        (0xf2a8b8, 217), // heat1
        (0xf47fa6, 211), // heat2
        (0xff4f86, 204), // heat3
        (0xd9a441, 179), // bar
        (0x170f04, 233), // onprimary
    ],
};

// ---- end of the generated block ----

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

/// The role of a token's log-probability (in nats): above -0.7 plain text, then the three
/// heat steps at -2.3 and -4.6 (p of 0.5, 0.1 and 0.01).
pub fn heat(logprob: f32) -> Role {
    if logprob > -0.7 {
        Role::Text
    } else if logprob > -2.3 {
        Role::Heat1
    } else if logprob > -4.6 {
        Role::Heat2
    } else {
        Role::Heat3
    }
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

    fn index_of(t: &Theme, r: Role) -> u8 {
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
    const FREE: [ThemeId; 4] = [ThemeId::Minimal, ThemeId::Cyberpunk, ThemeId::Ocean, ThemeId::Retro];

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
            assert_eq!((id.name(), id.label(), id.about(), id.light()), (t.name, t.label, t.about, t.light));
            assert!(!t.name.is_empty() && t.name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "{:?}: a name is lower-case words joined by hyphens", t.name);
            // ASCII, so that a label and a sentence draw with any glyph set
            assert!(!t.label.is_empty() && t.label.is_ascii(), "{}: {:?}", t.name, t.label);
            assert!(t.about.is_ascii() && t.about.ends_with('.') && !t.about.contains('\n') && t.about.len() <= 160, "{}: one sentence, {:?}", t.name, t.about);
            for r in Role::ALL {
                assert!(matches!(t.rgb(r), Color::Rgb(..)), "{} {r:?}", t.name);
                let Color::Indexed(i) = t.indexed(r) else { panic!("{} {r:?}", t.name) };
                assert!(i >= 16, "{} {r:?}: index {i} is one of the 16 colours a terminal lets the user redefine", t.name);
                assert_eq!((t.color(r, Depth::True), t.color(r, Depth::Indexed), t.color(r, Depth::None)), (t.rgb(r), t.indexed(r), Color::Reset));
            }
            // a light theme is one whose page is bright, and brighter than its text
            let page = luminance(t.rgb(Role::Surface));
            assert_eq!(t.light, page > luminance(t.rgb(Role::Text)), "{}", t.name);
            assert_eq!(t.light, page >= 0.2, "{}: the page has luminance {page:.3}", t.name);
            assert_eq!(t.kind(), if t.light { "light" } else { "dark" });
        }
        // display order: the project's own, the community palettes, then four more of ours
        let names: Vec<&str> = ThemeId::ALL.iter().map(|t| t.name()).collect();
        assert_eq!(names.len(), 18);
        assert_eq!(names[..4], ["copland", "night", "silver", "classic"]);
        assert_eq!(names[4..14], ["dracula", "catppuccin-mocha", "catppuccin-latte", "solarized-dark", "solarized-light", "nord", "gruvbox-dark", "gruvbox-light", "tokyo-night", "rose-pine"]);
        assert_eq!(names[14..], ["minimal", "cyberpunk", "ocean", "retro"]);
        assert_eq!(ThemeId::ALL.iter().filter(|t| t.light()).map(|t| t.name()).collect::<Vec<_>>(), ["silver", "catppuccin-latte", "solarized-light", "gruvbox-light"]);
        assert_eq!((DEFAULT, ThemeId::default()), (ThemeId::Classic, ThemeId::Classic), "today's colours stay the default of the module");
    }

    /// A theme is found by its name, whatever the case, and by nothing else.
    #[test]
    fn from_name_round_trips_every_name() {
        for id in ThemeId::ALL {
            assert_eq!(ThemeId::from_name(id.name()), Some(id));
            assert_eq!(ThemeId::from_name(&id.name().to_uppercase()), Some(id), "{}", id.name());
            assert_eq!(ThemeId::from_name(&format!("{} ", id.name())), None, "a name is not trimmed here: the setting stores it exact");
        }
        assert_eq!(ThemeId::from_name("Catppuccin-Mocha"), Some(ThemeId::CatppuccinMocha));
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

    /// The tables of this file are what `tools/themes.json` holds: `tools/gen_themes.py`
    /// writes them, and a table edited by hand (or a file edited without running the script)
    /// fails here.
    #[test]
    fn the_tables_are_what_themes_json_says() {
        let data: serde_json::Value = serde_json::from_str(include_str!("../../tools/themes.json")).expect("tools/themes.json");
        let roles: Vec<&str> = data["roles"].as_array().unwrap().iter().map(|r| r.as_str().unwrap()).collect();
        assert_eq!(roles, Role::ALL.map(role_name), "the roles of the file are the roles of `Role`, in order");
        let themes = data["themes"].as_array().unwrap();
        assert_eq!(themes.iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(), ThemeId::ALL.map(|t| t.name()), "the same themes in the same order");
        for (j, id) in themes.iter().zip(ThemeId::ALL) {
            let t = id.theme();
            assert_eq!((j["label"].as_str(), j["description"].as_str(), j["kind"].as_str()), (Some(t.label), Some(t.about), Some(t.kind())), "{}", t.name);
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
            if id != ThemeId::Classic {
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
        let c = contrast(CLASSIC.rgb(Role::Rule), CLASSIC.rgb(Role::Surface));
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
            if id == ThemeId::Classic {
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
        let (sd, nord, silver, rp, tn, latte) = (&SOLARIZED_DARK, &NORD, &SILVER, &ROSE_PINE, &TOKYO_NIGHT, &CATPPUCCIN_LATTE);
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
        let c = |r| CLASSIC.rgb(r);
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
        assert_eq!(active(), (ThemeId::Classic, Depth::True), "a thread starts on the default theme in 24-bit");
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
