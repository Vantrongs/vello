// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared paint must preserve every draw, its coverage buffer, and its compositing order.

use vello_cpu::color::palette::css;
use vello_cpu::kurbo::{Affine, BezPath, Rect, Shape, Stroke};
use vello_cpu::path_budget::PathBudget;
use vello_cpu::peniko::{BlendMode, Compose, Gradient, Mix};
use vello_cpu::{
    Level, Mask, Pixmap, RasterizerSettings, RenderContext, RenderMode, RenderSettings,
    ResetOptions, Resources,
};

fn context(threads: u16) -> RenderContext {
    RenderContext::new_with(
        64,
        32,
        RenderSettings {
            level: Level::baseline(),
            num_threads: threads,
        },
    )
}

fn render(ctx: &mut RenderContext, mode: RenderMode) -> Pixmap {
    let mut target = Pixmap::new(64, 32);
    ctx.flush();
    ctx.render_with(
        &mut target,
        &mut Resources::new(),
        RasterizerSettings {
            render_mode: mode,
            ..Default::default()
        },
    );
    target
}

fn line() -> BezPath {
    let mut path = BezPath::new();
    path.move_to((3.25, 4.5));
    path.line_to((52.75, 12.25));
    path
}

fn marker(ctx: &mut RenderContext) {
    // This pixel is outside all test geometry. Both frames overwrite it after the scene.
    let paint = ctx.paint().clone();
    ctx.set_paint(css::MAGENTA);
    ctx.fill_rect(&Rect::new(0., 0., 1., 1.));
    ctx.set_paint(paint);
}

#[test]
fn repeated_strokes_composite_each_antialiased_edge() {
    for color in [css::BLUE, css::BLUE.with_alpha(0.375)] {
        for &mode in modes() {
            let frame = |count, separated| {
                let mut ctx = context(0);
                ctx.set_stroke(Stroke::new(0.75));
                ctx.set_paint(color);
                for _ in 0..count {
                    if separated {
                        marker(&mut ctx);
                    }
                    ctx.stroke_path(&line());
                }
                marker(&mut ctx);
                render(&mut ctx, mode)
            };
            let single = frame(1, false);
            let repeated = frame(4, false);
            assert_eq!(frame(4, true).data(), repeated.data());
            assert!(
                single
                    .data()
                    .iter()
                    .zip(repeated.data())
                    .any(|(a, b)| a.a > 0 && b.a > a.a)
            );
        }
    }
}

fn modes() -> &'static [RenderMode] {
    &[
        #[cfg(feature = "u8_pipeline")]
        RenderMode::OptimizeSpeed,
        #[cfg(feature = "f32_pipeline")]
        RenderMode::OptimizeQuality,
    ]
}

fn transitions(ctx: &mut RenderContext, separated: bool) {
    let line = line();
    let budget = PathBudget::new(usize::MAX);
    let stroke = |ctx: &mut RenderContext, transform, prepared| {
        if separated {
            ctx.reset_transform();
            marker(ctx);
        }
        ctx.set_transform(transform);
        if prepared {
            ctx.try_stroke_path(&line, &budget).unwrap();
        } else {
            ctx.stroke_path(&line);
        }
        ctx.reset_transform();
    };
    ctx.set_paint(css::BLUE);
    ctx.fill_rect(&Rect::new(0., 14., 64., 22.));
    ctx.set_stroke(Stroke::new(1.25));
    for i in 0..600 {
        let shift = Affine::translate((f64::from(i % 11) * 0.125, f64::from(i % 65) * 0.25));
        stroke(ctx, shift, i % 17 == 0);
    }
    ctx.set_mask(Mask::from_parts(
        (0..2048).map(|i| (i % 239) as u8).collect(),
        64,
        32,
    ));
    stroke(ctx, Affine::IDENTITY, false);
    ctx.reset_mask();
    stroke(ctx, Affine::IDENTITY, true);
    ctx.set_paint(css::RED.with_alpha(0.5));
    stroke(ctx, Affine::IDENTITY, false);
    ctx.set_paint(
        Gradient::new_linear((2., 2.), (50., 4.))
            .with_stops([(0., css::RED), (1., css::GREEN)].as_slice()),
    );
    stroke(ctx, Affine::IDENTITY, false);
    ctx.set_paint(css::RED.with_alpha(0.5));
    stroke(ctx, Affine::IDENTITY, true);
    ctx.set_blend_mode(BlendMode::new(Mix::Multiply, Compose::SrcOver));
    stroke(ctx, Affine::IDENTITY, false);
    ctx.set_blend_mode(BlendMode::default());
    let clip = Rect::new(8.5, 6.25, 37.75, 25.25).to_path(0.1);
    ctx.push_clip_layer(&clip);
    stroke(ctx, Affine::IDENTITY, false);
    ctx.push_clip_path(&clip);
    stroke(ctx, Affine::translate((0., 1.25)), true);
    ctx.pop_clip();
    ctx.pop_layer();
    stroke(ctx, Affine::IDENTITY, false);
    marker(ctx);
}

#[test]
fn state_transitions_and_worker_coverage_match_individual_draws_after_reset() {
    for &mode in modes() {
        let mut reference = context(0);
        transitions(&mut reference, true);
        let expected = render(&mut reference, mode);
        for &threads in &[
            0,
            #[cfg(feature = "multithreading")]
            3,
        ] {
            let mut ctx = context(threads);
            for shrink in [false, true] {
                transitions(&mut ctx, false);
                assert_eq!(
                    render(&mut ctx, mode).data(),
                    expected.data(),
                    "{threads} workers, {mode:?}"
                );
                ctx.reset_with(ResetOptions { size: None, shrink });
                assert!(render(&mut ctx, mode).data().iter().all(|p| p.a == 0));
            }
        }
    }
}

#[cfg(feature = "multithreading")]
#[test]
fn queued_prepared_strokes_share_reserved_run_capacity() {
    let path = line();
    let rect = Rect::new(0.25, 2.5, 6.75, 12.5);
    let paint = css::BLUE.with_alpha(0.375);
    let mut ctx = context(2);
    // Warm both sides of the worker batch exchange using only ordinary draws.
    for _ in 0..2 {
        for _ in 0..32 {
            ctx.fill_rect(&rect);
        }
        ctx.flush();
        ctx.reset();
    }
    // Warm the caller's geometry and the graph with a single paint run.
    let warm = PathBudget::new(usize::MAX);
    for _ in 0..32 {
        ctx.try_stroke_path(&path, &warm).unwrap();
    }
    ctx.reset();

    let mut reference = context(0);
    for scene in [&mut ctx, &mut reference] {
        scene.set_paint(paint);
        scene.fill_rect(&rect);
    }
    for i in 0..12 {
        let shift = Affine::translate((0., f64::from(i) * 0.25));
        ctx.set_transform(shift);
        ctx.try_stroke_path(&path, &PathBudget::new(0))
            .expect("the pending worker fill and prepared stroke run fit warmed storage");
        reference.set_transform(shift);
        reference.stroke_path(&path);
    }
    assert_eq!(
        render(&mut ctx, RenderMode::default()).data(),
        render(&mut reference, RenderMode::default()).data()
    );
}
