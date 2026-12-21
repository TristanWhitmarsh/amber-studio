//! Look and feel: always light, styled after the platform's own design
//! (Windows 11 / macOS / GNOME), with the platform's UI font when available.
//!
//! egui draws its own widgets, so this matches colours, corner radii, spacing
//! and fonts rather than using native controls. `AMBER_STYLE=windows|macos|linux`
//! previews another platform's style.

use eframe::egui::{
    self, epaint::text::FontPriority, epaint::text::InsertFontFamily, Color32, CornerRadius,
    FontData, FontFamily, FontId, Margin, Shadow, Stroke, TextStyle, Theme, Vec2,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    Windows,
    MacOs,
    Linux,
}

impl Platform {
    pub fn current() -> Self {
        match std::env::var("AMBER_STYLE").ok().as_deref() {
            Some("windows") => return Platform::Windows,
            Some("macos") => return Platform::MacOs,
            Some("linux") => return Platform::Linux,
            _ => {}
        }
        if cfg!(target_os = "windows") {
            Platform::Windows
        } else if cfg!(target_os = "macos") {
            Platform::MacOs
        } else {
            Platform::Linux
        }
    }
}

/// Colours and metrics of one platform's light theme.
struct Palette {
    window: Color32,
    control: Color32,
    control_hover: Color32,
    control_active: Color32,
    border: Color32,
    border_hover: Color32,
    separator: Color32,
    text: Color32,
    field: Color32,
    faint: Color32,
    accent: Color32,
    radius: u8,
    body_size: f32,
    heading_size: f32,
    small_size: f32,
    button_padding: Vec2,
    item_spacing: Vec2,
}

fn palette(p: Platform) -> Palette {
    let rgb = Color32::from_rgb;
    match p {
        // Windows 11 Fluent, light.
        Platform::Windows => Palette {
            window: rgb(0xF3, 0xF3, 0xF3),
            control: rgb(0xFD, 0xFD, 0xFD),
            control_hover: rgb(0xF6, 0xF6, 0xF6),
            control_active: rgb(0xF0, 0xF0, 0xF0),
            border: rgb(0xD6, 0xD6, 0xD6),
            border_hover: rgb(0xC4, 0xC4, 0xC4),
            separator: rgb(0xE5, 0xE5, 0xE5),
            text: rgb(0x1B, 0x1B, 0x1B),
            field: rgb(0xFF, 0xFF, 0xFF),
            faint: rgb(0xEB, 0xEB, 0xEB),
            accent: rgb(0x00, 0x5F, 0xB8),
            radius: 4,
            body_size: 14.0,
            heading_size: 20.0,
            small_size: 12.0,
            button_padding: Vec2::new(10.0, 4.0),
            item_spacing: Vec2::new(8.0, 6.0),
        },
        // macOS Aqua, light.
        Platform::MacOs => Palette {
            window: rgb(0xEC, 0xEC, 0xEC),
            control: rgb(0xFF, 0xFF, 0xFF),
            control_hover: rgb(0xF7, 0xF7, 0xF7),
            control_active: rgb(0xE3, 0xE3, 0xE3),
            border: rgb(0xC9, 0xC9, 0xC9),
            border_hover: rgb(0xB5, 0xB5, 0xB5),
            separator: rgb(0xD8, 0xD8, 0xD8),
            text: rgb(0x24, 0x24, 0x24),
            field: rgb(0xFF, 0xFF, 0xFF),
            faint: rgb(0xE4, 0xE4, 0xE4),
            accent: rgb(0x00, 0x7A, 0xFF),
            radius: 5,
            body_size: 13.0,
            heading_size: 17.0,
            small_size: 11.0,
            button_padding: Vec2::new(8.0, 3.0),
            item_spacing: Vec2::new(8.0, 5.0),
        },
        // GNOME Adwaita, light.
        Platform::Linux => Palette {
            window: rgb(0xFA, 0xFA, 0xFA),
            control: rgb(0xEB, 0xEB, 0xEB),
            control_hover: rgb(0xE1, 0xE1, 0xE1),
            control_active: rgb(0xD4, 0xD4, 0xD4),
            border: rgb(0xD5, 0xD5, 0xD5),
            border_hover: rgb(0xC0, 0xC0, 0xC0),
            separator: rgb(0xE0, 0xE0, 0xE0),
            text: rgb(0x2E, 0x34, 0x36),
            field: rgb(0xFF, 0xFF, 0xFF),
            faint: rgb(0xF0, 0xF0, 0xF0),
            accent: rgb(0x35, 0x84, 0xE4),
            radius: 6,
            body_size: 14.0,
            heading_size: 18.0,
            small_size: 12.0,
            button_padding: Vec2::new(10.0, 5.0),
            item_spacing: Vec2::new(8.0, 6.0),
        },
    }
}

/// Apply the light theme and platform font for this platform.
pub fn apply(ctx: &egui::Context) {
    let platform = Platform::current();
    let pal = palette(platform);
    ctx.set_theme(egui::ThemePreference::Light);

    let mut style = (*ctx.style_of(Theme::Light)).clone();
    style.visuals = visuals(&pal);
    let s = &mut style.spacing;
    s.button_padding = pal.button_padding;
    s.item_spacing = pal.item_spacing;
    s.interact_size.y = pal.body_size + 2.0 * pal.button_padding.y + 2.0;
    s.menu_margin = Margin::same(6);
    s.window_margin = Margin::same(12);
    style.text_styles = [
        (TextStyle::Small, FontId::proportional(pal.small_size)),
        (TextStyle::Body, FontId::proportional(pal.body_size)),
        (TextStyle::Button, FontId::proportional(pal.body_size)),
        (TextStyle::Heading, FontId::proportional(pal.heading_size)),
        (TextStyle::Monospace, FontId::monospace(pal.body_size - 1.0)),
    ]
    .into();
    ctx.set_style_of(Theme::Light, style);

    match load_ui_font(platform) {
        Some((path, data)) => {
            tracing::info!("UI font: {path}");
            ctx.add_font(egui::epaint::text::FontInsert {
                name: "platform-ui".into(),
                data,
                families: vec![InsertFontFamily {
                    family: FontFamily::Proportional,
                    priority: FontPriority::Highest,
                }],
            });
        }
        None => tracing::info!("UI font: built-in (no platform font found)"),
    }
}

fn visuals(p: &Palette) -> egui::Visuals {
    let mut v = egui::Visuals::light();
    let r = CornerRadius::same(p.radius);
    let text = Stroke::new(1.0, p.text);

    v.panel_fill = p.window;
    v.window_fill = p.field;
    v.extreme_bg_color = p.field;
    v.text_edit_bg_color = Some(p.field);
    v.faint_bg_color = p.faint;
    v.hyperlink_color = p.accent;
    v.window_corner_radius = CornerRadius::same(p.radius + 4);
    v.menu_corner_radius = CornerRadius::same(p.radius + 2);
    v.window_stroke = Stroke::new(1.0, p.border);
    v.window_shadow = Shadow {
        offset: [0, 6],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(40),
    };
    v.popup_shadow = Shadow {
        offset: [0, 3],
        blur: 10,
        spread: 0,
        color: Color32::from_black_alpha(30),
    };
    v.selection.bg_fill = p.accent;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.slider_trailing_fill = true;
    v.handle_shape = egui::style::HandleShape::Circle;

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.window;
    w.noninteractive.weak_bg_fill = p.window;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.separator);
    w.noninteractive.fg_stroke = text;
    w.noninteractive.corner_radius = r;

    for (wv, fill, border) in [
        (&mut w.inactive, p.control, p.border),
        (&mut w.hovered, p.control_hover, p.border_hover),
        (&mut w.active, p.control_active, p.border_hover),
        (&mut w.open, p.control_active, p.border),
    ] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.bg_stroke = Stroke::new(1.0, border);
        wv.fg_stroke = text;
        wv.corner_radius = r;
        wv.expansion = 0.0;
    }
    // Pressed controls and focus rings use the accent colour.
    w.active.bg_stroke = Stroke::new(1.0, p.accent);
    v
}

/// Read the platform's UI font file. Returns (path, data).
fn load_ui_font(p: Platform) -> Option<(String, FontData)> {
    let mut candidates: Vec<(String, u32)> = Vec::new();
    match p {
        Platform::Windows => {
            let dir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".into());
            candidates.push((format!(r"{dir}\Fonts\segoeui.ttf"), 0));
        }
        Platform::MacOs => {
            candidates.push(("/System/Library/Fonts/SFNS.ttf".into(), 0));
            candidates.push(("/System/Library/Fonts/HelveticaNeue.ttc".into(), 0));
            candidates.push(("/System/Library/Fonts/Helvetica.ttc".into(), 0));
        }
        Platform::Linux => {
            if let Some(c) = fontconfig_sans() {
                candidates.push(c);
            }
            for f in [
                "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
                "/usr/share/fonts/cantarell/Cantarell-VF.otf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            ] {
                candidates.push((f.into(), 0));
            }
        }
    }
    for (path, index) in candidates {
        if let Ok(bytes) = std::fs::read(&path) {
            let mut data = FontData::from_owned(bytes);
            data.index = index;
            return Some((path, data));
        }
    }
    None
}

/// The desktop's sans-serif font according to fontconfig (Linux).
fn fontconfig_sans() -> Option<(String, u32)> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let out = std::process::Command::new("fc-match")
        .args(["--format=%{file}\n%{index}", "sans-serif:style=Regular"])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let mut lines = text.lines();
    let file = lines.next()?.trim().to_string();
    let index = lines
        .next()
        .and_then(|i| i.trim().parse().ok())
        .unwrap_or(0);
    let ext = file.rsplit('.').next()?.to_ascii_lowercase();
    // Only outline fonts: skip bitmap formats such as .pcf.
    matches!(ext.as_str(), "ttf" | "otf" | "ttc").then_some((file, index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_are_light_with_readable_text() {
        for p in [Platform::Windows, Platform::MacOs, Platform::Linux] {
            let pal = palette(p);
            let lum = |c: Color32| c.r() as u32 + c.g() as u32 + c.b() as u32;
            assert!(lum(pal.window) > 600, "{p:?} window not light");
            assert!(lum(pal.text) < 200, "{p:?} text not dark");
            assert!(!visuals(&pal).dark_mode);
        }
    }
}
