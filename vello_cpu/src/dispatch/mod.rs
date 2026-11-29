// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(feature = "multithreading")]
pub(crate) mod multi_threaded;
pub(crate) mod single_threaded;

use crate::RasterizerSettings;
use crate::kurbo::{Affine, BezPath, Rect, Stroke};
use crate::peniko::{BlendMode, Fill};
use core::fmt::Debug;
use vello_common::encode::EncodedPaint;
use vello_common::filter::FilterData;
use vello_common::mask::Mask;
use vello_common::paint::{ImageResolver, Paint};
use vello_common::pixmap::PixmapMut;

pub(crate) trait Dispatcher: Debug + Send {
    fn has_layers(&self) -> bool;
    fn fill_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        paint: Paint,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
    );
    fn stroke_path(
        &mut self,
        path: &BezPath,
        stroke: &Stroke,
        transform: Affine,
        paint: Paint,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
    );
    /// Fill a pixel-aligned rectangle with the current paint.
    fn fill_rect_fast(
        &mut self,
        rect: &Rect,
        paint: Paint,
        blend_mode: BlendMode,
        mask: Option<Mask>,
    );
    fn push_clip_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    );
    fn push_clip_rect(&mut self, rect: &Rect);
    fn pop_clip(&mut self);
    fn push_layer(
        &mut self,
        clip_path: Option<&BezPath>,
        fill_rule: Fill,
        clip_transform: Affine,
        blend_mode: BlendMode,
        opacity: f32,
        aliasing_threshold: Option<u8>,
        mask: Option<Mask>,
        filter_data: Option<FilterData>,
    );
    fn pop_layer(&mut self);
    fn reset(&mut self, width: u16, height: u16);
    fn flush(&mut self);
    fn rasterize(
        &self,
        target: PixmapMut<'_>,
        scene_width: u16,
        scene_height: u16,
        settings: RasterizerSettings,
        encoded_paints: &[EncodedPaint],
        image_resolver: &dyn ImageResolver,
    );
    fn is_multi_threaded(&self) -> bool;
}

#[cfg(test)]
fn render_clipped_fill(dispatcher: &mut impl Dispatcher) {
    use crate::kurbo::Shape;
    use crate::peniko::Mix;
    use crate::{Pixmap, Resources, TargetInit};
    use vello_common::color::palette::css::{BLUE, RED};
    use vello_common::paint::PremulColor;

    dispatcher.fill_path(
        &Rect::new(12.0, 12.0, 15.0, 15.0).to_path(0.1),
        Fill::NonZero,
        Affine::IDENTITY,
        Paint::Solid(PremulColor::from_alpha_color(BLUE)),
        Mix::Multiply.into(),
        None,
        None,
    );
    dispatcher.flush();
    let mut pixels = Pixmap::new(8, 8);
    dispatcher.rasterize(
        pixels.as_mut(),
        8,
        8,
        RasterizerSettings {
            target_init: TargetInit::Clear(RED),
            ..Default::default()
        },
        &[],
        &Resources::default().image_registry,
    );
    assert_eq!(pixels.data_as_u8_slice(), [255, 0, 0, 255].repeat(64));
}

#[cfg(test)]
fn render_complex_clip(dispatcher: &mut impl Dispatcher, include_gap: bool) -> crate::Pixmap {
    use crate::kurbo::Shape;
    use crate::peniko::Mix;
    use crate::{Pixmap, Resources};
    use vello_common::color::palette::css::BLUE;
    use vello_common::paint::PremulColor;

    let visible = Rect::new(1., 1., 3., 3.).to_path(0.1);
    let mut clip = visible.clone();
    clip.extend(Rect::new(29., 1., 31., 3.).path_elements(0.1));
    dispatcher.push_clip_path(&clip, Fill::NonZero, Affine::IDENTITY, None);
    let mut fill = |path: &BezPath, blend| {
        dispatcher.fill_path(
            path,
            Fill::NonZero,
            Affine::IDENTITY,
            Paint::Solid(PremulColor::from_alpha_color(BLUE)),
            blend,
            None,
            None,
        );
    };
    fill(&visible, BlendMode::default());
    if include_gap {
        fill(
            &Rect::new(10., 1., 13., 3.).to_path(0.1),
            Mix::Multiply.into(),
        );
    }
    dispatcher.pop_clip();
    dispatcher.flush();
    let mut pixels = Pixmap::new(32, 8);
    dispatcher.rasterize(
        pixels.as_mut(),
        32,
        8,
        RasterizerSettings::default(),
        &[],
        &Resources::default().image_registry,
    );
    pixels
}
