// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::peniko::BlendMode;
use alloc::vec::Vec;
use core::ops::Range;
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::mask::Mask;
use vello_common::paint::Paint;
use vello_common::path_budget::{CapacityExceeded, PathBudget};
use vello_common::record::{CommandRecorder, Drawable};
use vello_common::strip::Strip;
use vello_common::util::strip_bbox;

#[derive(Clone, Debug)]
pub(crate) struct RecordedFill {
    pub(crate) strip_range: Range<usize>,
    pub(crate) attrs: PaintFillAttrs,
}

impl Drawable for RecordedFill {
    fn bbox(&self, strips: &[Strip]) -> Option<RectU16> {
        strip_bbox(strips)
    }

    fn blend_mode(&self) -> Option<&BlendMode> {
        Some(&self.attrs.blend_mode)
    }
}

/// The first draw and shared paint state of a consecutive run. Strip ranges stay
/// in the graph so even identical overlapping strokes composite independently.
#[derive(Debug)]
pub(crate) struct PaintRun {
    first_draw: u32,
    pub(crate) attrs: PaintFillAttrs,
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct PaintFillAttrs {
    pub paint: Paint,
    pub blend_mode: BlendMode,
    pub mask: Option<Mask>,
    pub thread_idx: u16,
}

impl PaintFillAttrs {
    pub(crate) fn new(
        thread_idx: u16,
        paint: Paint,
        blend_mode: BlendMode,
        mask: Option<Mask>,
    ) -> Self {
        Self {
            thread_idx,
            paint,
            blend_mode,
            mask,
        }
    }

    fn matches_solid(&self, other: &Self) -> bool {
        matches!(self.paint, Paint::Solid(_))
            && self.mask.is_none()
            && other.mask.is_none()
            && self.thread_idx == other.thread_idx
            && self.blend_mode == other.blend_mode
            && self.paint == other.paint
    }
}

#[derive(Debug)]
pub(crate) struct FillRecorder {
    pub(crate) graph: CommandRecorder<Range<usize>>,
    pub(crate) runs: Vec<PaintRun>,
}

impl FillRecorder {
    pub(crate) fn new(scene_size: SizeU16) -> Self {
        Self {
            graph: CommandRecorder::with_scene_size(scene_size),
            runs: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self, scene_size: SizeU16) {
        self.graph.reset_with_scene_size(scene_size);
        self.runs.clear();
    }

    pub(crate) fn runs_in(
        &self,
        mut draws: Range<u32>,
    ) -> impl Iterator<Item = (u32, &PaintFillAttrs, &[Range<usize>])> {
        let mut idx = self
            .runs
            .partition_point(|r| r.first_draw <= draws.start)
            .saturating_sub(1);
        core::iter::from_fn(move || {
            if draws.is_empty() {
                return None;
            }
            let run = &self.runs[idx];
            let end = self
                .runs
                .get(idx + 1)
                .map_or(draws.end, |r| r.first_draw.min(draws.end));
            let ranges = &self.graph.draws[draws.start as usize..end as usize];
            let result = (idx as u32, &run.attrs, ranges);
            draws.start = end;
            idx += 1;
            Some(result)
        })
    }

    fn shares_last_paint(&self, attrs: &PaintFillAttrs) -> bool {
        self.runs
            .last()
            .is_some_and(|run| run.attrs.matches_solid(attrs))
    }

    pub(crate) fn reserve_draw(
        &mut self,
        pending: usize,
        attrs: &PaintFillAttrs,
        budget: &PathBudget,
    ) -> Result<(), CapacityExceeded> {
        self.graph.reserve_draws(pending + 1, budget)?;
        // Pending worker results may each introduce a different paint or alpha owner.
        if self.runs.capacity() - self.runs.len() <= pending
            && (pending != 0 || !self.shares_last_paint(attrs))
        {
            budget.reserve(&mut self.runs, pending + 1)?;
        }
        Ok(())
    }

    pub(crate) fn push_draw(&mut self, draw: RecordedFill, strips: &[Strip]) {
        let first_draw = self.graph.draws.len() as u32;
        let shared = self.shares_last_paint(&draw.attrs);
        self.graph.push_draw_with(draw, strips, |draw| {
            if !shared {
                self.runs.push(PaintRun {
                    first_draw,
                    attrs: draw.attrs,
                });
            }
            draw.strip_range
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vello_common::color::palette::css::{BLUE, RED};

    #[test]
    fn full_run_table_reuses_paint_and_meters_owner_changes_before_submission() {
        let mut recorder = FillRecorder::new(SizeU16::from_wh(4, 4));
        let attrs = PaintFillAttrs::new(0, BLUE.into(), BlendMode::default(), None);
        let other = PaintFillAttrs::new(0, RED.into(), BlendMode::default(), None);
        let push = |recorder: &mut FillRecorder, attrs| {
            recorder.push_draw(
                RecordedFill {
                    strip_range: 0..0,
                    attrs,
                },
                &[],
            );
        };
        push(&mut recorder, attrs.clone());
        while recorder.runs.len() < recorder.runs.capacity() {
            let paint = if recorder.runs.len().is_multiple_of(2) {
                &attrs
            } else {
                &other
            };
            push(&mut recorder, paint.clone());
        }
        let count = recorder.runs.len();
        let same = recorder.runs.last().unwrap().attrs.clone();
        let worker = PaintFillAttrs {
            thread_idx: 1,
            ..same.clone()
        };
        recorder
            .graph
            .reserve_draws(3, &PathBudget::new(usize::MAX))
            .unwrap();

        let no_growth = PathBudget::new(0);
        recorder.reserve_draw(0, &same, &no_growth).unwrap();
        push(&mut recorder, same.clone());
        assert_eq!(recorder.runs.len(), count);
        assert!(recorder.reserve_draw(0, &worker, &no_growth).is_err());
        assert!(
            recorder
                .reserve_draw(1, &same, &PathBudget::new(0))
                .is_err()
        );

        // One earlier worker result may start a run just before the prepared draw.
        // The meter also requires room for the old allocation during growth.
        let full = PathBudget::new((count + 2) * size_of::<PaintRun>());
        recorder.reserve_draw(1, &same, &full).unwrap();
        push(&mut recorder, worker);
        push(&mut recorder, same);
        assert_eq!(recorder.runs.len(), count + 2);
    }
}
