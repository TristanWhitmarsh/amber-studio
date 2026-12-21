//! Small custom widgets: intensity histogram with window markers.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};

use crate::data::stats::ChannelStats;

/// Draw a histogram (log counts) with the display window overlaid. Dragging
/// on it moves the nearest window edge. Returns true if the window changed.
pub fn histogram(
    ui: &mut egui::Ui,
    stats: &ChannelStats,
    window: &mut (f32, f32),
    color: [f32; 3],
) -> bool {
    let width = ui.available_width().max(60.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 42.0), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    let lo = stats.hist_lo;
    let hi = stats.hist_hi.max(lo + 1e-6);
    let n = stats.hist.len();
    let maxc = stats.hist.iter().copied().max().unwrap_or(1).max(1) as f32;
    let col = Color32::from_rgb(
        (color[0] * 200.0 + 40.0) as u8,
        (color[1] * 200.0 + 40.0) as u8,
        (color[2] * 200.0 + 40.0) as u8,
    );
    let bw = rect.width() / n as f32;
    for (i, &c) in stats.hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let h = ((c as f32).ln_1p() / maxc.ln_1p()) * (rect.height() - 2.0);
        let x0 = rect.left() + i as f32 * bw;
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(x0, rect.bottom() - h),
                Pos2::new(x0 + bw.max(1.0), rect.bottom()),
            ),
            0.0,
            col.gamma_multiply(0.7),
        );
    }
    let to_x = |v: f32| rect.left() + ((v - lo) / (hi - lo)).clamp(0.0, 1.0) * rect.width();
    let from_x = |x: f32| lo + ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) * (hi - lo);
    let x0 = to_x(window.0);
    let x1 = to_x(window.1);
    let stroke = Stroke::new(1.5, ui.visuals().strong_text_color());
    painter.line_segment(
        [Pos2::new(x0, rect.top()), Pos2::new(x0, rect.bottom())],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(x1, rect.top()), Pos2::new(x1, rect.bottom())],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(x0, rect.bottom()), Pos2::new(x1, rect.top())],
        Stroke::new(1.0, ui.visuals().weak_text_color()),
    );

    let mut changed = false;
    if let Some(p) = resp.interact_pointer_pos() {
        if resp.dragged() || resp.clicked() {
            let v = from_x(p.x);
            if (p.x - x0).abs() <= (p.x - x1).abs() {
                window.0 = v.min(window.1 - (hi - lo) * 1e-4);
            } else {
                window.1 = v.max(window.0 + (hi - lo) * 1e-4);
            }
            changed = true;
        }
    }
    resp.on_hover_text("Drag to move the window edges");
    changed
}
