//! The colour themes as data: for every theme, a 24-bit value and an index of the
//! 256-colour palette for each of the 22 roles. Drawing code of any front end asks for a
//! role, never for a hue; the terminal maps a role to a terminal colour at its depth, the
//! web page to a CSS custom property. `describe {what: ["themes"]}` returns `to_json()`.
//!
//! `tools/themes.json` is the one place a theme is edited. `tools/gen_themes.py` writes the
//! block between the two marker lines below from it. (`src/tui/theme.rs` keeps only the
//! mapping of a role to a terminal colour at a depth; the web server writes `themes.css`
//! from this table.)
//! Adding a theme: one entry in that file, run the script, and add the name to the choices
//! of the `display.theme` setting in `src/settings.rs` (`gen_themes.py --settings` prints
//! the list). The tests below fail when the table, the file and the setting disagree.

use serde_json::{json, Value};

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

    /// Every role, in declaration order.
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

    /// The role's name as `tools/themes.json`, `describe` and the page's CSS spell it.
    pub const fn name(self) -> &'static str {
        ROLE_NAMES[self as usize]
    }

    pub fn from_name(name: &str) -> Option<Role> {
        Role::ALL.into_iter().find(|r| r.name() == name)
    }
}

/// The 22 role names, in the order of `Role`.
pub const ROLE_NAMES: [&str; Role::COUNT] = ["surface", "raised", "sel", "rule", "text", "muted", "faint", "accent", "focus", "busy", "good", "warn", "error", "fp32", "n64", "dense", "moe", "heat1", "heat2", "heat3", "bar", "onprimary"];

/// One role of one theme: the 24-bit value (`0xRRGGBB`) and the 256-colour index.
pub type Ink = (u32, u8);

/// One theme: a value for every role.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    /// What the setting `display.theme` stores (`"tokyo-night"`).
    pub name: &'static str,
    /// The name as a list shows it.
    pub label: &'static str,
    /// `"dark"` or `"light"`.
    pub kind: &'static str,
    /// One sentence for the settings list.
    pub description: &'static str,
    /// The palette it comes from (`"tachibana"` for the project's own), for the credits.
    pub source: &'static str,
    /// That palette's licence, for the credits.
    pub licence: &'static str,
    /// In the order of `Role`.
    pub roles: [Ink; Role::COUNT],
}

impl Theme {
    pub const fn ink(&self, r: Role) -> Ink {
        self.roles[r as usize]
    }

    /// `#rrggbb`.
    pub fn hex(&self, r: Role) -> String {
        format!("#{:06x}", self.ink(r).0)
    }

    /// `{name, label, kind, description, source, licence, roles: {role: {hex, idx256}}}`.
    pub fn to_json(&self) -> Value {
        let roles: serde_json::Map<String, Value> = Role::ALL.into_iter().map(|r| (r.name().to_string(), json!({"hex": self.hex(r), "idx256": self.ink(r).1}))).collect();
        json!({"name": self.name, "label": self.label, "kind": self.kind, "description": self.description, "source": self.source, "licence": self.licence, "roles": roles})
    }
}

/// The theme the setting `display.theme` defaults to.
pub const DEFAULT: &str = "tokyo-night";

// ---- generated by tools/gen_themes.py from tools/themes.json: do not edit by hand ----

/// The themes, in the order every list shows them: the project's own first, then the
/// community palettes, then four more of the project's. `name` is what the setting
/// `display.theme` stores.
pub static THEMES: &[Theme] = &[
    Theme {
        name: "copland",
        label: "Copland",
        kind: "dark",
        description: "A sapphire-blue field with ice-blue ink, a cyan accent, amber for the console and lilac for the float reference.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "night",
        label: "Night",
        kind: "dark",
        description: "The default theme's hues on a near-black field, for a dim room or an OLED panel.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "silver",
        label: "Silver",
        kind: "light",
        description: "A light theme: a cool silver-grey field with navy ink and darkened data hues.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "classic",
        label: "Classic",
        kind: "dark",
        description: "The original look: a near-black field with ivory ink, crimson for what is live or wrong, amber for the console and cold blue for the float reference.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "dracula",
        label: "Dracula",
        kind: "dark",
        description: "The Dracula palette: a slate-violet field with a cyan accent, orange for the console and purple for the float reference.",
        source: "Dracula Theme",
        licence: "MIT (Dracula Theme)",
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
    },
    Theme {
        name: "catppuccin-mocha",
        label: "Catppuccin Mocha",
        kind: "dark",
        description: "Catppuccin's darkest flavour: a soft indigo-grey field with pastel hues and mauve as the accent.",
        source: "Catppuccin",
        licence: "MIT (Catppuccin)",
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
    },
    Theme {
        name: "catppuccin-latte",
        label: "Catppuccin Latte",
        kind: "light",
        description: "Catppuccin's light flavour: a pale grey-blue field with slate ink; the hues are darkened until they read as text.",
        source: "Catppuccin",
        licence: "MIT (Catppuccin)",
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
    },
    Theme {
        name: "solarized-dark",
        label: "Solarized Dark",
        kind: "dark",
        description: "Solarized on its dark teal base, with the accent colours lifted until they read as text.",
        source: "Solarized",
        licence: "MIT (Ethan Schoonover)",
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
    },
    Theme {
        name: "solarized-light",
        label: "Solarized Light",
        kind: "light",
        description: "Solarized on its cream base, with the accent colours darkened until they read as text.",
        source: "Solarized",
        licence: "MIT (Ethan Schoonover)",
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
    },
    Theme {
        name: "nord",
        label: "Nord",
        kind: "dark",
        description: "Nord: a Polar Night field, Frost blues for the accent and the float reference, Aurora colours for status and the console.",
        source: "Nord",
        licence: "MIT (Sven Greb)",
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
    },
    Theme {
        name: "gruvbox-dark",
        label: "Gruvbox Dark",
        kind: "dark",
        description: "Gruvbox dark at medium contrast: a warm charcoal field with cream ink and an orange accent.",
        source: "Gruvbox",
        licence: "MIT/X11 (morhetz)",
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
    },
    Theme {
        name: "gruvbox-light",
        label: "Gruvbox Light",
        kind: "light",
        description: "Gruvbox light at medium contrast: a cream field with dark brown ink and an orange accent.",
        source: "Gruvbox",
        licence: "MIT/X11 (morhetz)",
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
    },
    Theme {
        name: "tokyo-night",
        label: "Tokyo Night",
        kind: "dark",
        description: "The default: Tokyo Night in its darker Night variant, an ink-blue field with a blue accent, sand yellow for the console and purple for the float reference.",
        source: "Tokyo Night",
        licence: "MIT (Enkia)",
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
    },
    Theme {
        name: "rose-pine",
        label: "Rose Pine",
        kind: "dark",
        description: "The main Rose Pine variant: a dusky aubergine field with soft ink, iris as the accent, rose for the console and pine for the float reference.",
        source: "Rose Pine",
        licence: "MIT (Rose Pine)",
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
    },
    Theme {
        name: "minimal",
        label: "Minimal",
        kind: "dark",
        description: "Neutral greys with a single blue accent; the data hues are kept soft so the screen stays close to monochrome.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "cyberpunk",
        label: "Cyberpunk",
        kind: "dark",
        description: "Deep blue-black with a magenta accent and cyan for focus and live things; acid yellow marks the console.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "ocean",
        label: "Ocean",
        kind: "dark",
        description: "A deep sea-blue field with pale blue ink and a seafoam accent; sand and coral carry the warm data.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
    Theme {
        name: "retro",
        label: "Retro",
        kind: "dark",
        description: "An amber phosphor terminal: brown-black field and amber ink in three strengths, with tinted phosphors for the data.",
        source: "tachibana",
        licence: "part of tachibana (the project's own palette)",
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
    },
];

// ---- end of the generated block ----

/// The theme of a name, whatever its case.
pub fn theme(name: &str) -> Option<&'static Theme> {
    THEMES.iter().find(|t| t.name.eq_ignore_ascii_case(name))
}

/// The log-probabilities (in nats) at which a token's colour steps: p of 0.5, 0.1, 0.01.
pub const HEAT: [f32; 3] = [-0.7, -2.3, -4.6];

/// The role of a token's log-probability: above the first step plain text, then the three
/// heat roles.
pub fn heat(logprob: f32) -> Role {
    if logprob > HEAT[0] {
        Role::Text
    } else if logprob > HEAT[1] {
        Role::Heat1
    } else if logprob > HEAT[2] {
        Role::Heat2
    } else {
        Role::Heat3
    }
}

/// `{roles: [22 names], default, themes: [Theme::to_json]}`.
pub fn to_json() -> Value {
    json!({"roles": ROLE_NAMES, "default": DEFAULT, "themes": THEMES.iter().map(|t| t.to_json()).collect::<Vec<_>>()})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings;

    #[test]
    fn roles_have_their_names_in_order_and_heat_steps_at_the_thresholds() {
        assert_eq!(Role::ALL.len(), ROLE_NAMES.len());
        for (i, r) in Role::ALL.into_iter().enumerate() {
            assert_eq!((r as usize, Role::from_name(r.name())), (i, Some(r)));
        }
        assert_eq!((Role::Surface.name(), Role::N64.name(), Role::OnPrimary.name()), ("surface", "n64", "onprimary"));
        assert_eq!([heat(-0.1), heat(-0.7), heat(-2.0), heat(-2.3), heat(-4.0), heat(-4.6), heat(-9.0)], [Role::Text, Role::Heat1, Role::Heat1, Role::Heat2, Role::Heat2, Role::Heat3, Role::Heat3]);
        let t = Theme { name: "t", label: "T", kind: "dark", description: "d", source: "s", licence: "l", roles: [(0x0a1b2c, 17); Role::COUNT] };
        let v = t.to_json();
        assert_eq!(v["roles"]["onprimary"], json!({"hex": "#0a1b2c", "idx256": 17}));
        assert_eq!(v["roles"].as_object().unwrap().len(), 22);
        assert_eq!(to_json()["roles"].as_array().unwrap().len(), 22);
        assert_eq!(to_json()["default"], DEFAULT);
    }

    /// The table is what `tools/themes.json` holds: `tools/gen_themes.py` wrote it, and a
    /// table edited by hand fails here. As data it is the file again, field for field.
    #[test]
    fn the_table_is_what_themes_json_says() {
        let data: Value = serde_json::from_str(include_str!("../tools/themes.json")).expect("tools/themes.json");
        assert_eq!(data["roles"], json!(ROLE_NAMES), "the roles of themes.json, in order");
        let file = data["themes"].as_array().expect("themes");
        assert_eq!(THEMES.len(), file.len(), "run tools/gen_themes.py");
        assert_eq!(THEMES.len(), 18);
        for (t, f) in THEMES.iter().zip(file) {
            assert_eq!(&t.to_json(), f, "{}: run tools/gen_themes.py", t.name);
            assert!(matches!(t.kind, "dark" | "light"), "{}", t.name);
            assert_eq!(theme(&t.name.to_uppercase()).map(|x| x.name), Some(t.name));
        }
        assert_eq!(to_json()["themes"], data["themes"]);
        assert!(theme("no-such-theme").is_none());
    }

    /// The setting `display.theme` offers exactly these themes, in this order, under these
    /// labels, and its default is `DEFAULT`.
    #[test]
    fn the_theme_setting_offers_the_table_and_defaults_to_its_default() {
        let def = settings::def(settings::key::THEME).expect("the display.theme setting");
        let offered: Vec<(String, String)> = def.choices().iter().map(|(value, label)| (value.as_str().unwrap_or("").to_string(), label.to_string())).collect();
        let themes: Vec<(String, String)> = THEMES.iter().map(|t| (t.name.to_string(), t.label.to_string())).collect();
        assert_eq!(offered, themes, "src/settings.rs (display.theme) and tools/themes.json differ: `tools/gen_themes.py --settings` prints the list");
        assert_eq!(def.default_value(), json!(DEFAULT));
        assert!(theme(DEFAULT).is_some());
        // today's colours stay available under their own name
        assert!(theme("classic").is_some());
    }
}
