//! GPUI rendering and pointer inspection using the same coordinates as the plotted curves.

use super::{CARD, EDGE, INK, MUTED, Studio};
use crate::plots::{PALETTE, Plot};
use gpui::*;

fn label(text: String, x: f32, y: f32, color: u32, window: &mut Window, cx: &mut App) {
    let run = TextRun {
        len: text.len(),
        font: window.text_style().font(),
        color: rgb(color).into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    let line = window
        .text_system()
        .shape_line(text.into(), px(11.), &[run], None);
    let _ = line.paint(
        point(px(x), px(y)),
        px(15.),
        TextAlign::Left,
        None,
        window,
        cx,
    );
}
fn rect(window: &mut Window, x: f32, y: f32, w: f32, h: f32, c: u32, r: f32) {
    window.paint_quad(
        fill(Bounds::new(point(px(x), px(y)), size(px(w), px(h))), rgb(c)).corner_radii(px(r)),
    )
}
fn draw(p: Plot, b: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
    let x = f32::from(b.origin.x) + 58.;
    let y = f32::from(b.origin.y) + 15.;
    let w = (f32::from(b.size.width) - 80.).max(1.);
    let h = (f32::from(b.size.height) - 46.).max(1.);
    let xy = |i: usize, n: f64| point(px(x + w * p.x(i)), px(y + h * p.y(n)));
    for j in 0..=4 {
        let t = j as f64 / 4.;
        let yy = y + h * t as f32;
        rect(window, x, yy, w, 1., EDGE, 0.);
        label(
            p.metric.format(p.max - (p.max - p.min) * t),
            x - 57.,
            yy - 7.,
            MUTED,
            window,
            cx,
        );
    }
    if p.epochs.is_empty() || p.raw.iter().flatten().all(Option::is_none) {
        return;
    }
    let count = p.epochs.len();
    let ticks = count.min((w / 70.) as usize + 1);
    for j in 0..ticks {
        let i = j * (count - 1) / (ticks - 1).max(1);
        let xx = x + w * p.x(i);
        rect(window, xx, y, 1., h, 0x222d3b, 0.);
        label(
            format!("{}", p.epochs[i]),
            xx - 4.,
            y + h + 9.,
            MUTED,
            window,
            cx,
        );
    }
    label("epoch".into(), x - 54., y + h + 9., MUTED, window, cx);
    if let Some(i) = p.best {
        let xx = x + w * p.x(i);
        for k in 0..(h / 7.) as usize {
            rect(window, xx, y + 7. * k as f32, 1., 3., PALETTE[2], 0.)
        }
        rect(window, xx - 3., y - 6., 7., 7., PALETTE[2], 4.);
    }
    for (col, &color) in p.colors.iter().enumerate() {
        let mut start = 0;
        while start < count {
            if p.raw[col][start].is_none() {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < count && p.raw[col][end].is_some() {
                end += 1
            }
            let coord = |i: usize| xy(i, p.raw[col][i].unwrap());
            if end - start > 1 {
                let mut stroke = PathBuilder::stroke(px(2.2));
                let mut area = PathBuilder::fill();
                stroke.move_to(coord(start));
                area.move_to(point(coord(start).x, px(y + h)));
                for i in start..end {
                    let pt = coord(i);
                    area.line_to(pt);
                    if i != start {
                        stroke.line_to(pt)
                    }
                }
                area.line_to(point(coord(end - 1).x, px(y + h)));
                area.close();
                if let Ok(path) = area.build() {
                    window.paint_path(path, rgba((color << 8) | 16));
                }
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, rgb(color));
                }
            }
            for i in start..end {
                if count > 24 && i + 1 != end {
                    continue;
                }
                let pt = coord(i);
                rect(
                    window,
                    f32::from(pt.x) - 2.8,
                    f32::from(pt.y) - 2.8,
                    5.6,
                    5.6,
                    color,
                    3.,
                );
            }
            start = end;
        }
    }
    let pos = window.mouse_position();
    if !b.contains(&pos) {
        return;
    }
    let i = (((f32::from(pos.x) - x) / w).clamp(0., 1.) * (count - 1) as f32).round() as usize;
    let xx = x + w * p.x(i);
    rect(window, xx, y, 1., h, 0x8492a8, 0.);
    let tx = if xx > x + w / 2. { xx - 166. } else { xx + 12. };
    let ty = y + 6.;
    let tooltip_h = 26. + 19. * p.labels.len() as f32;
    rect(window, tx - 1., ty - 1., 155., tooltip_h + 2., 0x50617a, 3.);
    rect(window, tx, ty, 153., tooltip_h, 0x101723, 2.);
    label(
        format!("Epoch {}", p.epochs[i]),
        tx + 10.,
        ty + 6.,
        INK,
        window,
        cx,
    );
    for col in 0..p.labels.len() {
        let c = p.colors[col];
        let text = if let Some(n) = p.raw[col][i] {
            let yy = f32::from(xy(i, n).y);
            rect(window, xx - 5., yy - 5., 10., 10., c, 5.);
            rect(window, xx - 2., yy - 2., 4., 4., CARD, 2.);
            p.metric.format(n)
        } else {
            "—".into()
        };
        let yy = ty + 26. + 19. * col as f32;
        label(p.labels[col].clone(), tx + 10., yy, c, window, cx);
        label(text, tx + 90., yy, INK, window, cx);
    }
}

pub fn chart(p: Plot, height: f32, cx: &mut Context<Studio>) -> impl IntoElement {
    let mut legend = div().flex().gap_4().items_center();
    for idx in 0..p.labels.len() {
        let value = p.raw[idx]
            .last()
            .copied()
            .flatten()
            .map(|n| p.metric.format(n))
            .unwrap_or_else(|| "—".into());
        legend = legend.child(
            div()
                .text_color(rgb(p.colors[idx]))
                .child(format!("●  {}  {value}", p.labels[idx])),
        );
    }
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .bg(rgb(CARD))
        .border_1()
        .border_color(rgb(EDGE))
        .rounded(px(3.))
        .p_2()
        .gap_2()
        .child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap_1()
                .child(
                    div()
                        .text_size(px(15.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(p.metric.title()),
                )
                .child(legend),
        )
        .child(
            div()
                .w_full()
                .h(px(height))
                .on_mouse_move(cx.listener(|_, _, _, cx| cx.notify()))
                .child(canvas(|_, _, _| (), move |b, _, w, cx| draw(p, b, w, cx)).size_full()),
        )
}
