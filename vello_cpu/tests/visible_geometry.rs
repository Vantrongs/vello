// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Fills whose geometry reaches far beyond the view, or whose winding numbers are
//! large, render the pixels the geometry covers: checked pixel by pixel against a
//! sampled reference, under an allocator that refuses any request over 1 GiB.

use std::alloc::{GlobalAlloc, Layout, System};
use vello_cpu::kurbo::{
    Affine, BezPath, Circle, CubicBez, ParamCurve, ParamCurveExtrema, PathEl, PathSeg, Point, Rect,
    Shape,
};
use vello_cpu::peniko::Fill;
use vello_cpu::{Pixmap, RenderContext, Resources, color::palette::css::BLACK};

/// Refuses requests over `CAP`, so code that sizes a buffer by the coordinates aborts
/// instead of exhausting the machine.
struct Capped;

#[derive(Clone, Copy, Default)]
struct AllocationStats {
    live: isize,
    peak: isize,
    largest: usize,
}

std::thread_local! {
    static STATS: std::cell::Cell<Option<AllocationStats>> = const { std::cell::Cell::new(None) };
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, AllocationStats) {
    STATS.set(Some(AllocationStats::default()));
    let result = f();
    (result, STATS.take().unwrap())
}

const CAP: usize = 1 << 30;

// SAFETY: forwards to `System`.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > CAP {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract is `System`'s.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            STATS.with(|stats| {
                stats.set(stats.get().map(|mut s| {
                    s.live += layout.size() as isize;
                    s.peak = s.peak.max(s.live);
                    s.largest = s.largest.max(layout.size());
                    s
                }));
            });
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: `p` came from `alloc` above.
        unsafe { System.dealloc(p, layout) };
        STATS.with(|stats| {
            stats.set(stats.get().map(|mut s| {
                s.live -= layout.size() as isize;
                s
            }));
        });
    }
}

#[global_allocator]
static ALLOC: Capped = Capped;

const SIZE: u16 = 100;

/// The alpha of each pixel, row by row, of `path` filled black under `affine`.
fn render(path: &BezPath, rule: Fill, affine: Affine) -> Vec<u8> {
    draw(|ctx| {
        ctx.set_fill_rule(rule);
        ctx.set_transform(affine);
        ctx.fill_path(path);
    })
}

/// The alpha of each pixel, row by row, of what `paint` draws black.
fn draw(paint: impl FnOnce(&mut RenderContext)) -> Vec<u8> {
    let mut ctx = RenderContext::new(SIZE, SIZE);
    ctx.set_paint(BLACK);
    paint(&mut ctx);
    alphas(&mut ctx)
}

fn alphas(ctx: &mut RenderContext) -> Vec<u8> {
    ctx.flush();
    let mut pixmap = Pixmap::new(SIZE, SIZE);
    ctx.render(&mut pixmap, &mut Resources::new());
    pixmap.data().iter().map(|p| p.a).collect()
}

/// The segments of `path` under `affine` (as the renderer transforms them, in `f64`),
/// each subpath closed.
fn device_segments(path: &BezPath, affine: Affine) -> Vec<PathSeg> {
    let mut segs = Vec::new();
    let (mut start, mut last) = (Point::ZERO, Point::ZERO);
    let close = |segs: &mut Vec<PathSeg>, last: Point, start: Point| {
        if last != start {
            segs.push(PathSeg::Line(vello_cpu::kurbo::Line::new(last, start)));
        }
    };
    for el in path.elements() {
        match affine * *el {
            PathEl::MoveTo(p) => {
                close(&mut segs, last, start);
                (start, last) = (p, p);
            }
            PathEl::LineTo(p) => {
                segs.push(PathSeg::Line(vello_cpu::kurbo::Line::new(last, p)));
                last = p;
            }
            PathEl::QuadTo(p1, p2) => {
                segs.push(PathSeg::Quad(vello_cpu::kurbo::QuadBez::new(last, p1, p2)));
                last = p2;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                segs.push(PathSeg::Cubic(CubicBez::new(last, p1, p2, p3)));
                last = p3;
            }
            PathEl::ClosePath => {
                close(&mut segs, last, start);
                last = start;
            }
        }
    }
    close(&mut segs, last, start);
    segs
}

/// Where `seg` crosses the row y = `c`, and in which direction, found on the curve
/// itself: split at its extrema, then bisected to adjacent `f64` parameters.
fn crossings(seg: &PathSeg, c: f64, out: &mut Vec<(f64, i32)>) {
    if let PathSeg::Line(l) = *seg {
        let (a, b) = (l.p0, l.p1);
        if (a.y <= c) != (b.y <= c) {
            let x = if (c - a.y).abs() <= (c - b.y).abs() {
                a.x + (c - a.y) / (b.y - a.y) * (b.x - a.x)
            } else {
                b.x + (c - b.y) / (a.y - b.y) * (a.x - b.x)
            };
            out.push((x, if b.y > a.y { 1 } else { -1 }));
        }
        return;
    }
    let mut ts: Vec<f64> = seg.extrema().into_iter().collect();
    ts.sort_by(f64::total_cmp);
    ts.insert(0, 0.0);
    ts.push(1.0);
    let at = |t: f64| match t {
        0.0 => seg.start(),
        1.0 => seg.end(),
        _ => seg.eval(t),
    };
    for w in ts.windows(2) {
        let (mut lo, mut hi) = (w[0], w[1]);
        let (y0, y1) = (at(lo).y, at(hi).y);
        if (y0 <= c) == (y1 <= c) {
            continue;
        }
        loop {
            let mid = lo + 0.5 * (hi - lo);
            if !(mid > lo && mid < hi) {
                break;
            }
            if (seg.eval(mid).y <= c) == (y0 <= c) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // Between adjacent parameters the curve is the chord joining them (which, for
        // coordinates around 1e30, can be 1e14 px long).
        let (a, b) = (at(lo), at(hi));
        let x = if (c - a.y).abs() <= (c - b.y).abs() {
            a.x + (c - a.y) / (b.y - a.y) * (b.x - a.x)
        } else {
            b.x + (c - b.y) / (a.y - b.y) * (a.x - b.x)
        };
        out.push((x, if y1 > y0 { 1 } else { -1 }));
    }
}

/// The coverage of each pixel by the fill of `segs`, from 16 × 16 samples each.
fn coverage(segs: &[PathSeg], rule: Fill) -> Vec<f64> {
    const N: usize = 16;
    let size = usize::from(SIZE);
    let mut cov = vec![0.0; size * size];
    let mut row = Vec::new();
    for sy in 0..size * N {
        let c = (sy as f64 + 0.5) / N as f64;
        row.clear();
        for seg in segs {
            crossings(seg, c, &mut row);
        }
        row.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut k = 0;
        let mut winding = 0;
        for sx in 0..size * N {
            let x = (sx as f64 + 0.5) / N as f64;
            while k < row.len() && row[k].0 < x {
                winding += row[k].1;
                k += 1;
            }
            let inside = match rule {
                Fill::NonZero => winding != 0,
                Fill::EvenOdd => winding % 2 != 0,
            };
            if inside {
                cov[(sy / N) * size + sx / N] += 1.0 / (N * N) as f64;
            }
        }
    }
    cov
}

/// Renders `path` filled under `affine` and compares each pixel with the sampled
/// coverage: within the flattening tolerance (a quarter pixel) plus the sampling's
/// error, and close on average.
fn matches_coverage(name: &str, path: &BezPath, rule: Fill, affine: Affine) {
    let alphas = render(path, rule, affine);
    let cov = coverage(&device_segments(path, affine), rule);
    let mut worst = (0.0, 0);
    let mut sum = 0.0;
    for (i, (&a, &c)) in alphas.iter().zip(&cov).enumerate() {
        let d = (f64::from(a) - 255.0 * c).abs();
        sum += d;
        if d > worst.0 {
            worst = (d, i);
        }
    }
    let (x, y) = (worst.1 % usize::from(SIZE), worst.1 / usize::from(SIZE));
    let mean = sum / alphas.len() as f64;
    assert!(
        worst.0 <= 90.0,
        "{name}: pixel ({x}, {y}) has alpha {}, coverage {:.3}",
        alphas[worst.1],
        cov[worst.1]
    );
    assert!(mean <= 2.0, "{name}: mean difference {mean:.3}");
}

/// `n` copies of the square `r`, clockwise on the device (y down) or not.
fn squares(p: &mut BezPath, r: Rect, n: usize, clockwise: bool) {
    let corners = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)];
    for _ in 0..n {
        p.move_to(corners[0]);
        for i in 1..4 {
            p.line_to(corners[if clockwise { i } else { 4 - i }]);
        }
        p.close_path();
    }
}

/// Asserts every pixel has alpha `a` (opaque or transparent).
fn uniform(name: &str, alphas: &[u8], a: u8) {
    let wrong = alphas.iter().filter(|&&x| x != a).count();
    assert_eq!(wrong, 0, "{name}: {wrong} pixels are not {a}");
}

/// Many contours in one fill: the winding counter of rows left of the view (and of
/// tiles in it) holds any count, also a multiple of 2^16.
#[test]
fn winding_numbers_beyond_16_bits() {
    let around = Rect::new(-10.0, -10.0, 110.0, 110.0);
    let inside = Rect::new(10.0, 10.0, 90.0, 90.0);
    let cases: [(&str, Rect, usize, usize, Fill, u8); 6] = [
        (
            "65536 around the view",
            around,
            65_536,
            0,
            Fill::NonZero,
            255,
        ),
        (
            "131072 around less 65536",
            around,
            131_072,
            65_536,
            Fill::NonZero,
            255,
        ),
        (
            "65536 each way around",
            around,
            65_536,
            65_536,
            Fill::NonZero,
            0,
        ),
        ("65536 in view", inside, 65_536, 0, Fill::NonZero, 255),
        ("65536 even-odd", around, 65_536, 0, Fill::EvenOdd, 0),
        ("65537 even-odd", around, 65_537, 0, Fill::EvenOdd, 255),
    ];
    for (name, r, cw, ccw, rule, a) in cases {
        let mut p = BezPath::new();
        squares(&mut p, r, cw, true);
        squares(&mut p, r, ccw, false);
        let alphas = render(&p, rule, Affine::IDENTITY);
        if r == around {
            uniform(name, &alphas, a);
        } else {
            // The interior of the inner square, away from its anti-aliased edges.
            let interior: Vec<u8> = (0..usize::from(SIZE) * usize::from(SIZE))
                .filter(|i| {
                    let (x, y) = (i % 100, i / 100);
                    (12..88).contains(&x) && (12..88).contains(&y)
                })
                .map(|i| alphas[i])
                .collect();
            uniform(name, &interior, a);
        }
    }
}

fn cubic(p: [(f64, f64); 4]) -> BezPath {
    let mut path = BezPath::new();
    path.move_to(p[0]);
    path.curve_to(p[1], p[2], p[3]);
    path.close_path();
    path
}

/// Both rules, for shapes whose rules agree or whose holes are the test.
const RULES: [Fill; 2] = [Fill::NonZero, Fill::EvenOdd];

/// Cubics with control points far beyond `f32` (and `f64` squares) whose ends are in
/// the view: near its ends each runs straight to the view's edge, and the parts far
/// out still count in the view's winding.
#[test]
fn huge_controls_with_visible_ends() {
    let cases = [
        (
            "bent 1e24",
            [(10.0, 10.0), (1e24, 10.0), (-1e24, 50.0), (20.0, 90.0)],
        ),
        (
            "slanted 1e30",
            [(10.0, 10.0), (1e30, 1e30), (-1e30, 1e30), (90.0, 20.0)],
        ),
        (
            "slanted 1e300",
            [(10.0, 10.0), (1e300, 1e300), (-1e300, 1e300), (90.0, 20.0)],
        ),
        (
            "swung 1e24",
            [(10.0, 10.0), (1e24, 0.0), (-1e24, 1e24), (20.0, 90.0)],
        ),
    ];
    for (name, p) in cases {
        for rule in RULES {
            matches_coverage(
                &format!("{name} {rule:?}"),
                &cubic(p),
                rule,
                Affine::IDENTITY,
            );
        }
    }
    let mut quad = BezPath::new();
    quad.move_to((10.0, 10.0));
    quad.quad_to((1e28, -1e28), (90.0, 90.0));
    quad.close_path();
    matches_coverage("quad 1e28", &quad, Fill::NonZero, Affine::IDENTITY);
}

/// The fills of `tests/huge_segments.rs` under a transform that compresses x by 1e20,
/// and under a nearly singular one; with controls at 1e24 and at 1e300.
#[test]
fn huge_controls_under_degenerate_transforms() {
    let squash = Affine::scale_non_uniform(1e-20, 1.0);
    let linear =
        Affine::rotate(30_f64.to_radians()) * Affine::new([1e-20, 0.0, 0.3, 1.0, 0.0, 0.0]);
    let at = linear * Point::new(10.0, 10.0);
    let nearly_singular = Affine::translate((50.0 - at.x, 50.0 - at.y)) * linear;
    for m in [1e24, 1e300] {
        let bent = cubic([(10.0, 10.0), (m, 10.0), (-m, 50.0), (20.0, 90.0)]);
        for (name, affine) in [("squashed", squash), ("nearly singular", nearly_singular)] {
            matches_coverage(&format!("{name} {m:e}"), &bent, Fill::NonZero, affine);
        }
    }
}

/// An ellipse of four cubics, clockwise on the device, through the middles of the
/// sides of the box `left, top, right, bottom` and tangent to them there. The sides
/// are given exactly, and the middle `c` apart from them: at 1e300, `30 + r - r` is 0.
fn oval(left: f64, top: f64, right: f64, bottom: f64, c: Point) -> BezPath {
    const K: f64 = 0.552_284_749_830_793_4;
    let (kx, ky) = (K * (right - left) / 2.0, K * (bottom - top) / 2.0);
    let mut p = BezPath::new();
    p.move_to((right, c.y));
    p.curve_to((right, c.y + ky), (c.x + kx, bottom), (c.x, bottom));
    p.curve_to((c.x - kx, bottom), (left, c.y + ky), (left, c.y));
    p.curve_to((left, c.y - ky), (c.x - kx, top), (c.x, top));
    p.curve_to((c.x + kx, top), (right, c.y - ky), (right, c.y));
    p.close_path();
    p
}

/// A circle of radius `r` around the view's middle (as an oval: at 1e300 its middle
/// is lost in its sides).
fn around(r: f64) -> BezPath {
    oval(
        50.0 - r,
        50.0 - r,
        50.0 + r,
        50.0 + r,
        Point::new(50.0, 50.0),
    )
}

/// Shapes far larger than the view enclose it, with holes in it, by either rule.
#[test]
fn enclosing_fills_and_holes() {
    let hole = Circle::new((40.0, 60.0), 30.0).to_path(0.1);
    for r in [1e9, 1e30, 1e300] {
        let around = around(r);
        let mut ring = around.clone();
        ring.extend(hole.iter());
        let mut reversed = around.clone();
        reversed.extend(hole.reverse_subpaths().iter());
        let square = Rect::new(-r, -r, r, r).to_path(0.1);
        let mut square_ring = square.clone();
        square_ring.extend(hole.iter());
        for rule in RULES {
            for (name, path) in [
                ("around", &around),
                ("ring", &ring),
                ("reversed ring", &reversed),
                ("square ring", &square_ring),
            ] {
                matches_coverage(
                    &format!("{name} {r:e} {rule:?}"),
                    path,
                    rule,
                    Affine::IDENTITY,
                );
            }
        }
    }
}

/// Huge ovals touching the middle of each edge of the view from inside and from
/// outside: the clip finds tangent crossings without losing or doubling a piece.
#[test]
fn huge_curves_tangent_to_each_edge() {
    for r in [1e6, 1e300] {
        let d = 2.0 * r;
        let cases = [
            ("top, inside", oval(-r, 0.0, r, d, Point::new(50.0, r))),
            ("top, outside", oval(-r, -d, r, 0.0, Point::new(50.0, -r))),
            (
                "bottom, inside",
                oval(-r, 100.0 - d, r, 100.0, Point::new(50.0, 100.0 - r)),
            ),
            (
                "bottom, outside",
                oval(-r, 100.0, r, 100.0 + d, Point::new(50.0, 100.0 + r)),
            ),
            ("left, inside", oval(0.0, -r, d, r, Point::new(r, 50.0))),
            ("left, outside", oval(-d, -r, 0.0, r, Point::new(-r, 50.0))),
            (
                "right, inside",
                oval(100.0 - d, -r, 100.0, r, Point::new(100.0 - r, 50.0)),
            ),
            (
                "right, outside",
                oval(100.0, -r, 100.0 + d, r, Point::new(100.0 + r, 50.0)),
            ),
        ];
        for (name, path) in cases {
            matches_coverage(
                &format!("{name} {r:e}"),
                &path,
                Fill::NonZero,
                Affine::IDENTITY,
            );
        }
    }
}

/// Huge contours of opposite direction cancel in the view where both enclose it.
#[test]
fn opposite_windings_cancel() {
    for r in [1e9, 1e300] {
        let d = 2.0 * r;
        let a = oval(-r, 30.0, r, d, Point::new(50.0, r));
        let b = oval(-r, 70.0, r, d, Point::new(50.0, r));
        let mut both = a.clone();
        both.extend(a.reverse_subpaths().iter());
        matches_coverage(
            &format!("reversed {r:e}"),
            &both,
            Fill::NonZero,
            Affine::IDENTITY,
        );
        let mut band = a.clone();
        band.extend(b.reverse_subpaths().iter());
        for rule in RULES {
            matches_coverage(
                &format!("band {r:e} {rule:?}"),
                &band,
                rule,
                Affine::IDENTITY,
            );
        }
    }
}

/// Lines 2e9 px long through the view: as `f32` their position near the view was
/// lost (a 1 px step at 2e7 px), so a fill's diagonal edge moved by up to 32 px.
#[test]
fn long_lines_through_the_view() {
    let mut triangle = BezPath::new();
    triangle.move_to((-1e9, -1e9 + 0.3));
    triangle.line_to((1e9, 1e9 + 0.3));
    triangle.line_to((-1e9, 1e9));
    triangle.close_path();
    for rule in RULES {
        matches_coverage(
            &format!("diagonal {rule:?}"),
            &triangle,
            rule,
            Affine::IDENTITY,
        );
    }
}

/// A cubic of ordinary size (control box under `SPLIT_EXTENT`) too curved for 16
/// quadratics within the tolerance, seen where 16 of them are farthest from it (7 px):
/// it is flattened in blocks within the tolerance.
#[test]
fn curves_beyond_sixteen_quadratics() {
    let c = CubicBez::new(
        (-30_000.0, 50.0),
        (60_000.0, 60_000.0),
        (-60_000.0, -60_000.0),
        (30_000.0, 50.0),
    );
    let shift = Point::new(50.0, 50.0) - c.eval(0.263);
    let s = cubic([c.p0 + shift, c.p1 + shift, c.p2 + shift, c.p3 + shift].map(|p| (p.x, p.y)));
    matches_coverage("s curve", &s, Fill::NonZero, Affine::IDENTITY);
}

/// The reference uses only the analytic half-plane x < y, never interpolation
/// between the enormous endpoints whose cancellation this test exercises.
#[test]
fn huge_diagonal_preserves_the_visible_half_plane() {
    for m in [1e20, 1e100, 1e200, 1e300] {
        let mut path = BezPath::new();
        path.move_to((-m, -m));
        path.line_to((m, m));
        path.line_to((-m, m));
        path.close_path();
        for path in [&path, &path.reverse_subpaths()] {
            for rule in RULES {
                let alpha = render(path, rule, Affine::IDENTITY);
                assert_eq!(alpha[10 * usize::from(SIZE) + 20], 0, "outside x < y");
                assert_eq!(alpha[90 * usize::from(SIZE) + 20], 255, "inside x < y");
                for y in 0..usize::from(SIZE) {
                    for x in 0..usize::from(SIZE) {
                        let expected = if x < y {
                            255
                        } else if x > y {
                            0
                        } else {
                            128
                        };
                        assert!(
                            i16::from(alpha[y * usize::from(SIZE) + x]).abs_diff(expected) <= 1,
                            "{m:e} {rule:?}: pixel ({x}, {y}), expected {expected}, actual {}",
                            alpha[y * usize::from(SIZE) + x]
                        );
                    }
                }
            }
        }
    }
}

/// Compare to a small triangle which bypasses huge-segment clipping. Its visible
/// half-plane is known from the slope and the exactly representable translation.
#[test]
fn huge_slanted_lines_match_small_geometry() {
    let triangle = |m: f64, slope: f64| {
        let mut path = BezPath::new();
        path.move_to((-m, -slope * m));
        path.line_to((m, slope * m));
        path.line_to((-m * slope.signum(), m * slope.abs()));
        path.close_path();
        path
    };
    for m in [1e12, 1e20, 1e100, 1e200, 1e300] {
        for slope in [-2.0, -0.5, 0.5, 2.0] {
            // At 1e12 these integer translations are represented in the endpoints;
            // beyond 2^53, an affine translation can itself disappear before clipping.
            let affine = if m == 1e12 {
                Affine::translate((13.0, 77.0))
            } else {
                Affine::IDENTITY
            };
            let huge = triangle(m, slope);
            let small = triangle(200.0, slope);
            for path in [&huge, &huge.reverse_subpaths()] {
                for rule in RULES {
                    let actual = render(path, rule, affine);
                    let expected = render(&small, rule, affine);
                    for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert!(
                            actual.abs_diff(*expected) <= 1,
                            "m={m:e}, slope={slope}, {rule:?}, pixel ({}, {}): actual {actual}, expected {expected}",
                            i % usize::from(SIZE),
                            i / usize::from(SIZE)
                        );
                    }
                }
            }
        }
    }
}

/// A huge line nearly horizontal or nearly vertical through the view, huge in one
/// direction only: either is enough for it to be clipped before it becomes `f32`.
#[test]
fn huge_lines_long_in_one_direction_only() {
    for m in [1e12, 1e20, 1e100, 1e300] {
        // Its only edge in the view runs from (-m, 30) to (m, 70): y = 50 there.
        let mut horizontal = BezPath::new();
        horizontal.move_to((-m, 30.0));
        horizontal.line_to((m, 70.0));
        horizontal.line_to((m, 1000.0));
        horizontal.line_to((-m, 1000.0));
        horizontal.close_path();
        // Its only edge in the view runs from (30, -m) to (70, m): x = 50 there.
        let mut vertical = BezPath::new();
        vertical.move_to((30.0, -m));
        vertical.line_to((70.0, m));
        vertical.line_to((1000.0, m));
        vertical.line_to((1000.0, -m));
        vertical.close_path();
        for (name, path, edge_is_horizontal) in [
            ("horizontal", &horizontal, true),
            ("vertical", &vertical, false),
        ] {
            for path in [path, &path.reverse_subpaths()] {
                for rule in RULES {
                    let alpha = render(path, rule, Affine::IDENTITY);
                    for y in 0..usize::from(SIZE) {
                        for x in 0..usize::from(SIZE) {
                            let beyond_edge = if edge_is_horizontal { y } else { x } >= 50;
                            let expected = if beyond_edge { 255 } else { 0 };
                            let actual = alpha[y * usize::from(SIZE) + x];
                            assert!(
                                actual.abs_diff(expected) <= 1,
                                "{name} {m:e} {rule:?}: pixel ({x}, {y}), expected {expected}, actual {actual}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// A rectangle whose sides are huge horizontal lines covers its rows, filled or as a
/// clip: both flatten it twice, the second time clipping its sides.
#[test]
fn huge_rectangle_fills_and_clips_its_rows() {
    let rect = Rect::new(-1e12, 10.0, 1e12, 90.0).to_path(0.1);
    let view = Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE)).to_path(0.1);
    let filled = render(&rect, Fill::NonZero, Affine::IDENTITY);
    let clipped = draw(|ctx| {
        ctx.push_clip_path(&rect);
        ctx.fill_path(&view);
        ctx.pop_clip();
    });
    for (name, alpha) in [("filled", &filled), ("clipped", &clipped)] {
        for (i, &actual) in alpha.iter().enumerate() {
            let y = i / usize::from(SIZE);
            let expected = if (10..90).contains(&y) { 255 } else { 0 };
            assert_eq!(actual, expected, "{name}: pixel {i} in row {y}");
        }
    }
}

#[test]
fn hidden_prefix_preserves_each_visible_dash_pixel() {
    use vello_cpu::kurbo::{Cap, Stroke};
    for exp in [12, 41, 82, 203, 900] {
        let length = 2.0_f64.powi(exp);
        let phase = [6, 2, 4, 8][(exp % 4) as usize];
        let mut path = BezPath::new();
        path.move_to((-length, 20.));
        path.line_to((100., 20.));
        let pixels = draw(|ctx| {
            ctx.set_stroke(
                Stroke::new(2.)
                    .with_caps(Cap::Butt)
                    .with_dashes(0., [7., 3.]),
            );
            ctx.stroke_path(&path);
        });
        for (i, alpha) in pixels.into_iter().enumerate() {
            let (x, y) = (i % usize::from(SIZE), i / usize::from(SIZE));
            let on = (19..21).contains(&y) && (x + phase) % 10 < 7;
            assert_eq!(alpha, if on { 255 } else { 0 }, "2^{exp} pixel ({x},{y})");
        }
    }
}

#[test]
fn closed_dashed_curve_under_shear_matches_explicit_dashes() {
    use vello_cpu::kurbo::{Stroke, dash};
    let mut path = BezPath::new();
    path.move_to((10., 20.));
    path.curve_to((70., -6.), (60., 60.), (25., 70.));
    path.close_path();
    let affine = Affine::new([1., 0.1, 0.24, 1., 0., 0.]);
    let solid = Stroke::new(3.);
    let dashed = solid.clone().with_dashes(1.5, [5., 0., 4.]);
    let pieces: BezPath = dash(path.iter(), dashed.dash_offset, &dashed.dash_pattern).collect();
    let stroke = |path, style| {
        draw(|ctx| {
            ctx.set_transform(affine);
            ctx.set_stroke(style);
            ctx.stroke_path(path);
        })
    };
    assert_eq!(stroke(&pieces, solid), stroke(&path, dashed));
}

#[test]
fn mixed_dash_patterns_keep_resolvable_gaps() {
    use vello_cpu::kurbo::{Cap, Stroke};
    let mut short = vec![1. / 1024.; 1024];
    short.extend([8., 8.]);
    let mut long = vec![1e-6; 4095];
    long.push(64.);
    for width in [1., 4.] {
        for (pattern, offset, length) in [(&short, 0., 34.), (&long, 1., 50.)] {
            let mut path = BezPath::new();
            path.move_to((0., 4.5));
            path.line_to((length, 4.5));
            let pixels = draw(|ctx| {
                ctx.set_stroke(
                    Stroke::new(width)
                        .with_caps(Cap::Butt)
                        .with_dashes(offset, pattern),
                );
                ctx.stroke_path(&path);
            });
            if offset == 0. {
                assert_eq!(pixels[4 * 100 + 12], 0);
                assert_eq!(pixels[4 * 100 + 5], 255);
                assert_eq!(pixels[4 * 100 + 22], 255);
            } else {
                assert!(pixels.iter().all(|&p| p == 0));
            }
        }
    }
}

#[test]
fn finite_transformed_hairlines_match_identity_pixels() {
    use vello_cpu::kurbo::{Cap, Stroke};
    let line = |sx: f64, sy: f64, dash: bool| {
        draw(|ctx| {
            let mut p = BezPath::new();
            p.move_to((1. / sx, 2.5 / sy));
            p.line_to((3. / sx, 2.5 / sy));
            let mut stroke = Stroke::new(1. / sy).with_caps(Cap::Butt);
            if dash {
                stroke = stroke.with_dashes(0., [1. / sx, 1. / sx]);
            }
            ctx.set_stroke(stroke);
            ctx.set_transform(Affine::scale_non_uniform(sx, sy));
            ctx.stroke_path(&p);
        })
    };
    for dashed in [false, true] {
        let expected = line(1., 1., dashed);
        assert_eq!(expected[201], 255);
        for (sx, sy) in [(1e-160, 1.), (1e-180, 1e-180)] {
            assert!(line(sx, sy, dashed) == expected, "{sx} {sy} {dashed}");
        }
    }
}

#[test]
fn long_hairline_matches_prepared_coverage() {
    use vello_common::{
        path_budget::PathBudget,
        strip_generator::{PathStyle, StripGenerator},
    };
    use vello_cpu::kurbo::{Cap, Stroke};
    let style = Stroke::new(1.).with_caps(Cap::Butt);
    let mut path = BezPath::new();
    path.move_to((-1e40, 2.5));
    path.line_to((1e40, 2.5));
    let mut generator = StripGenerator::new(64, 4, vello_cpu::Level::baseline());
    let prepared = generator
        .prepare_path(
            path.iter(),
            PathStyle::Stroke(&style),
            Affine::IDENTITY,
            None,
            &PathBudget::new(65536),
        )
        .unwrap();
    let mut ctx = RenderContext::new(64, 4);
    ctx.set_stroke(style);
    ctx.stroke_path(&path);
    ctx.flush();
    let mut pixmap = Pixmap::new(64, 4);
    ctx.render(&mut pixmap, &mut Resources::new());
    for (i, p) in pixmap.data().iter().enumerate() {
        let y = (i / 64) as f32 + 0.5;
        let x = (i % 64) as f32 + 0.5;
        let inside = prepared
            .edges()
            .iter()
            .filter(|l| l.p0.x < x && ((l.p0.y <= y) != (l.p1.y <= y)))
            .count()
            % 2
            == 1;
        assert_eq!(inside, i / 64 == 2);
        assert_eq!(p.a, if inside { 255 } else { 0 });
    }
}

#[test]
fn padded_gradient_uses_last_repeated_stop() {
    use vello_cpu::color::palette::css::WHITE;
    use vello_cpu::peniko::{Extend, Gradient};
    let mut grad = Gradient::new_linear((0., 0.), (8., 0.))
        .with_stops([(0., BLACK), (1., BLACK), (1., WHITE)].as_slice());
    grad.extend = Extend::Pad;
    let mut ctx = RenderContext::new(16, 1);
    ctx.set_paint(grad);
    ctx.fill_rect(&Rect::new(0., 0., 16., 1.));
    ctx.flush();
    let mut pixmap = Pixmap::new(16, 1);
    ctx.render(&mut pixmap, &mut Resources::new());
    for (i, p) in pixmap.data().iter().enumerate() {
        assert_eq!(
            *p,
            if i < 8 { BLACK } else { WHITE }.premultiply().to_rgba8()
        );
    }
}

#[test]
fn subnormal_hairline_preserves_coverage() {
    use vello_cpu::kurbo::{Cap, Stroke};
    let render = |start, end, y, width, scale| {
        draw(|ctx| {
            let mut path = BezPath::new();
            path.move_to((start, y));
            path.line_to((end, y));
            ctx.set_transform(Affine::scale(scale));
            ctx.set_stroke(Stroke::new(width).with_caps(Cap::Butt));
            ctx.stroke_path(&path);
        })
    };
    let reference = render(0.1, 0.5, 2.5, 0.8, 1.);
    assert!(reference[200] > 0);
    assert!(render(1e-309, 5e-309, 2.5e-308, 8e-309, 1e308) == reference);
}

#[test]
fn dense_zero_length_dashes_respect_caps() {
    use vello_cpu::kurbo::{Cap, Stroke};
    for cap in [Cap::Butt, Cap::Round, Cap::Square] {
        let pixels = draw(|ctx| {
            let mut path = BezPath::new();
            path.move_to((2., 4.));
            path.line_to((80., 4.));
            ctx.set_stroke(Stroke::new(3.).with_caps(cap).with_dashes(0., [0., 0.01]));
            ctx.stroke_path(&path);
        });
        if cap == Cap::Butt {
            assert!(pixels.iter().all(|&alpha| alpha == 0));
        } else {
            assert_eq!(pixels[4 * 100 + 40], 255);
        }
    }
}

#[test]
fn zero_length_butt_dashes_join_subpixel_gaps() {
    use vello_cpu::kurbo::{Cap, Stroke};
    let mut pattern = vec![1. / 64., 1. / 64.];
    for _ in 0..1024 {
        pattern.extend([0., 1. / 64.]);
    }
    pattern.extend([2., 32.]);
    let pixels = draw(|ctx| {
        let mut path = BezPath::new();
        path.move_to((2., 4.));
        path.line_to((80., 4.));
        ctx.set_stroke(
            Stroke::new(3.)
                .with_caps(Cap::Butt)
                .with_dashes(0., pattern.as_slice()),
        );
        ctx.stroke_path(&path);
    });
    assert_eq!(pixels[4 * 100 + 10], 0);
    assert_eq!(pixels[4 * 100 + 19], 255);
}

#[test]
fn leading_butt_gap_survives_a_long_period() {
    use vello_cpu::kurbo::{Cap, Stroke};
    let pixels = draw(|ctx| {
        ctx.set_stroke(
            Stroke::new(3.)
                .with_caps(Cap::Butt)
                .with_dashes(0., [0., 4., 1e20, 8.]),
        );
        ctx.stroke_path(&vello_cpu::kurbo::Line::new((2., 4.), (80., 4.)).to_path(0.1));
    });
    assert_eq!(pixels[4 * 100 + 3], 0);
    assert_eq!(pixels[4 * 100 + 6], 255);
}

#[test]
fn wide_subpaths_match_single_shot_kurbo() {
    use vello_cpu::kurbo::{self, Cap, Join, Stroke, StrokeOpts};

    let mut path = BezPath::new();
    path.move_to((8., 10.));
    path.line_to((90., 80.));
    path.line_to((8., 80.));
    path.line_to((90., 10.));
    path.close_path();
    path.move_to((8., 10.));
    path.line_to((90., 80.));
    path.curve_to((45., 98.), (20., 91.), (55., 30.));
    let solid = Stroke::new(4.)
        .with_caps(Cap::Square)
        .with_join(Join::Miter);
    for invalid in [false, true] {
        if invalid {
            path.move_to((3., 90.));
            path.line_to((f64::NAN, 90.));
            path.move_to((8., 95.));
            path.line_to((85., 95.));
        }
        for style in [solid.clone(), solid.clone().with_dashes(1., [9., 3.])] {
            let outline = kurbo::stroke(&path, &style, &StrokeOpts::default(), 0.25);
            let expected = render(&outline, Fill::NonZero, Affine::IDENTITY);
            let actual = draw(|ctx| {
                ctx.set_stroke(style);
                ctx.stroke_path(&path);
            });
            assert_eq!(expected.iter().all(|&a| a == 0), invalid);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn dense_wide_dashes_stop_at_capacity_and_retry() {
    use vello_cpu::kurbo::{Cap, Stroke};
    use vello_cpu::{RenderSettings, StrokeError, path_budget::PathBudget};

    let mut path = BezPath::new();
    for row in 0..8 {
        let y = f64::from(12 + 10 * row);
        path.move_to((2., y));
        path.line_to((98., y));
    }
    let style = Stroke::new(2.)
        .with_caps(Cap::Butt)
        .with_dashes(0., [0.03125, 0.03125]);
    let prior = |ctx: &mut RenderContext| ctx.fill_rect(&Rect::new(0., 0., 8., 8.));
    let expected = draw(|ctx| {
        prior(ctx);
        ctx.set_stroke(style.clone());
        ctx.stroke_path(&path);
    });
    let before = draw(prior);
    assert_ne!(before, expected);
    let check = |num_threads| {
        let mut ctx = RenderContext::new_with(
            SIZE,
            SIZE,
            RenderSettings {
                num_threads,
                ..Default::default()
            },
        );
        ctx.set_paint(BLACK);
        prior(&mut ctx);
        ctx.set_stroke(style.clone());
        let (result, stats) = measure(|| ctx.try_stroke_path(&path, &PathBudget::new(64 * 1024)));
        eprintln!(
            "dense dashes, {num_threads} threads: peak {} bytes",
            stats.peak
        );
        assert!(matches!(result, Err(StrokeError::Capacity(_))));
        assert!(stats.peak < 128 * 1024, "peak {} bytes", stats.peak);
        assert_eq!(alphas(&mut ctx), before);
        ctx.try_stroke_path(&path, &PathBudget::new(16 << 20))
            .unwrap();
        assert_eq!(alphas(&mut ctx), expected);
    };
    check(0);
    #[cfg(feature = "multithreading")]
    check(2);
}

#[test]
fn long_wide_subpath_checks_capacity_before_expansion() {
    use vello_cpu::{
        Level,
        kurbo::Stroke,
        path_budget::PathBudget,
        strip_generator::{PathStyle, StripGenerator},
    };

    for y in [1000., 10.] {
        let mut path = BezPath::new();
        path.move_to((1., y));
        for i in 1..=100_000 {
            path.line_to((1. + f64::from(i) / 1024., y));
        }
        let style = Stroke::new(2.);
        for (bytes, max_peak) in [(0, 0), (4096, 128 * 1024)] {
            let mut generator = StripGenerator::new(SIZE, SIZE, Level::baseline());
            let (result, stats) = measure(|| {
                generator.prepare_path(
                    &path,
                    PathStyle::Stroke(&style),
                    Affine::IDENTITY,
                    None,
                    &PathBudget::new(bytes),
                )
            });
            eprintln!("polyline y={y}, budget={bytes}: peak {} bytes", stats.peak);
            assert!(result.is_err());
            assert!(stats.peak <= max_peak, "peak {} bytes", stats.peak);
        }
    }
}

#[test]
fn refused_stroke_leaves_prior_paint_and_can_be_retried() {
    use vello_cpu::{kurbo::Stroke, path_budget::PathBudget};
    let path = Rect::new(12.25, 13.5, 84., 92.).to_path(0.1);
    let style = Stroke::new(7.).with_dashes(1., [4., 3.]);
    let paint = |ctx: &mut RenderContext| {
        ctx.fill_rect(&Rect::new(0., 0., 8., 8.));
        ctx.set_stroke(style.clone());
    };
    let expected = draw(paint);
    let refused = draw(|ctx| {
        paint(ctx);
        assert!(ctx.try_stroke_path(&path, &PathBudget::new(0)).is_err());
    });
    assert_eq!(refused, expected);
    let retried = draw(|ctx| {
        paint(ctx);
        assert!(ctx.try_stroke_path(&path, &PathBudget::new(4096)).is_err());
        ctx.try_stroke_path(&path, &PathBudget::new(1 << 20))
            .unwrap();
    });
    assert_eq!(
        retried,
        draw(|ctx| {
            paint(ctx);
            ctx.stroke_path(&path);
        })
    );
}

#[test]
fn partial_dash_table_refuses_before_selecting_phase() {
    use vello_cpu::{StrokeError, kurbo::Stroke, path_budget::PathBudget};
    let path = Rect::new(12., 13., 84., 92.).to_path(0.1);
    for width in [0.25, 7.] {
        let setup = |ctx: &mut RenderContext| {
            ctx.fill_rect(&Rect::new(0., 0., 8., 8.));
            ctx.set_stroke(Stroke::new(width).with_dashes(4.5, [1.; 16]));
        };
        let refuse = |ctx: &mut RenderContext| {
            setup(ctx);
            assert!(matches!(
                ctx.try_stroke_path(&path, &PathBudget::new(96)),
                Err(StrokeError::Capacity(_))
            ));
        };
        assert_eq!(draw(refuse), draw(setup));
        assert_eq!(
            draw(|ctx| {
                refuse(ctx);
                ctx.try_stroke_path(&path, &PathBudget::new(1 << 20))
                    .unwrap();
            }),
            draw(|ctx| {
                setup(ctx);
                ctx.stroke_path(&path);
            })
        );
    }
}

#[test]
fn refused_indexed_paint_does_not_allocate() {
    use vello_cpu::{StrokeError, path_budget::PathBudget, peniko::Gradient};
    let path = Rect::new(12., 13., 84., 92.).to_path(0.1);
    let prior = |ctx: &mut RenderContext| ctx.fill_rect(&Rect::new(0., 0., 8., 8.));
    for image in [false, true] {
        let actual = draw(|ctx| {
            prior(ctx);
            if image {
                ctx.set_paint(vello_cpu::Image {
                    image: vello_cpu::ImageSource::Pixmap(std::sync::Arc::new(Pixmap::new(1, 1))),
                    sampler: vello_cpu::peniko::ImageSampler::default(),
                });
            } else {
                let stops: Vec<_> = (0..32).map(|i| (i as f32 / 31., BLACK)).collect();
                ctx.set_paint(
                    Gradient::new_linear((0., 0.), (8., 0.)).with_stops(stops.as_slice()),
                );
            }
            let (result, stats) = measure(|| ctx.try_stroke_path(&path, &PathBudget::new(0)));
            assert!(matches!(result, Err(StrokeError::Capacity(_))));
            assert_eq!(stats.peak, 0);
        });
        assert_eq!(actual, draw(prior));
    }
}

#[test]
fn failed_tile_or_strip_growth_preserves_every_storage_mode() {
    use vello_cpu::{
        Level,
        path_budget::PathBudget,
        strip_generator::{GenerationMode, PathStyle, StripGenerator, StripStorage},
    };
    let path = Circle::new((41.5, 41.5), 30.).to_path(0.1);
    for warm_tiles in [false, true] {
        for mode in [
            GenerationMode::Append,
            GenerationMode::Replace,
            GenerationMode::ReplaceAfter(1),
        ] {
            let mut generator = StripGenerator::new(100, 100, Level::baseline());
            let mut storage = StripStorage::new(mode);
            generator.generate_filled_rect_fast(&Rect::new(1., 1., 5., 5.), &mut storage, None);
            storage.strips.shrink_to_fit();
            storage.alphas.shrink_to_fit();
            let before = (storage.strips.clone(), storage.alphas.clone());
            if warm_tiles {
                generator.generate_filled_path(
                    &path,
                    Fill::NonZero,
                    Affine::IDENTITY,
                    None,
                    &mut StripStorage::default(),
                    None,
                );
            }
            let prepared = generator
                .prepare_path(
                    &path,
                    PathStyle::Fill(Fill::NonZero),
                    Affine::IDENTITY,
                    None,
                    &PathBudget::new(1 << 20),
                )
                .unwrap();
            assert!(
                prepared
                    .try_submit(None, &mut storage, &PathBudget::new(0))
                    .is_err()
            );
            assert_eq!(storage.strips, before.0);
            assert_eq!(storage.alphas, before.1);
            assert_eq!(storage.generation_mode(), mode);
        }
    }
}

#[test]
fn recorder_growth_refuses_warmed_stroke() {
    use vello_cpu::path_budget::PathBudget;
    let path = Rect::new(5., 5., 12., 12.).to_path(0.1);
    let image = |attempt| {
        draw(|ctx| {
            ctx.try_stroke_path(&path, &PathBudget::new(1 << 20))
                .unwrap();
            for _ in 1..4 {
                ctx.fill_rect(&Rect::new(3., 3., 4., 4.));
            }
            ctx.flush();
            if attempt {
                ctx.set_transform(Affine::translate((10., 10.)));
                assert!(ctx.try_stroke_path(&path, &PathBudget::new(0)).is_err());
            }
        })
    };
    assert_eq!(image(true), image(false));
}

#[cfg(feature = "multithreading")]
#[test]
fn prepared_batch_under_a_complex_clip_matches_single_thread() {
    use vello_cpu::{RenderSettings, path_budget::PathBudget};
    let mut clip = BezPath::new();
    for x in (0..512).step_by(3) {
        clip.extend(Rect::new(x as f64 + 0.25, 0., x as f64 + 1.75, 512.).to_path(0.1));
    }
    let image = |num_threads| {
        let mut ctx = RenderContext::new_with(
            512,
            512,
            RenderSettings {
                num_threads,
                ..Default::default()
            },
        );
        let path = Rect::new(1., 1., 20., 20.).to_path(0.1);
        ctx.fill_path(&path);
        ctx.push_clip_path(&clip);
        ctx.fill_rect(&Rect::new(0., 0., 15., 15.));
        ctx.try_stroke_path(&path, &PathBudget::new(1 << 20))
            .unwrap();
        ctx.push_clip_rect(&Rect::new(0., 0., 512., 512.));
        ctx.try_stroke_path(&path, &PathBudget::new(1 << 20))
            .unwrap();
        let (_, stats) = measure(|| ctx.pop_clip());
        assert!(
            stats.largest < 8192,
            "flush allocated {} bytes",
            stats.largest
        );
        ctx.pop_clip();
        ctx.flush();
        let mut pixmap = Pixmap::new(512, 512);
        ctx.render(&mut pixmap, &mut Resources::new());
        pixmap
    };
    assert_eq!(image(2).data(), image(0).data());
}

#[test]
fn compact_cad_stroke_heap() {
    use vello_cpu::RenderSettings;
    use vello_cpu::kurbo::Stroke;
    use vello_cpu::path_budget::PathBudget;

    let mut ctx = RenderContext::new_with(
        128,
        128,
        RenderSettings {
            num_threads: 0,
            ..Default::default()
        },
    );
    let mut pixmap = Pixmap::new(128, 128);
    let mut resources = Resources::new();
    let mut line = BezPath::new();
    line.move_to((0.25, 0.5));
    line.line_to((4.75, 2.25));
    ctx.set_stroke(Stroke::new(0.75));
    ctx.set_paint(BLACK);
    let budget = PathBudget::new(usize::MAX);
    let ((), stats) = measure(|| {
        for i in 0..330_000 {
            ctx.set_transform(Affine::translate((
                f64::from(i % 123),
                f64::from(i / 123 % 125),
            )));
            ctx.try_stroke_path(&line, &budget).unwrap();
        }
        ctx.flush();
        ctx.render(&mut pixmap, &mut resources);
    });
    // Includes strip generation, coverage, row commands, and both recording stages.
    assert!(stats.peak <= 70 * 1024 * 1024, "peak {} bytes", stats.peak);
    assert!(pixmap.data().iter().any(|pixel| pixel.a != 0));
}
