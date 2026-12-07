//! `ClothoidArc` — a clothoid (Euler spiral) arc implementing `path_traits`.
//!
//! Curvature varies linearly from `ks` to `ke` over `length`.
//! Heading: `θ(s) = θ₀ + ks·s + ½·(ke−ks)·s²/L`
//! Curvature: `κ(s) = ks + (ke−ks)·s/L`

use path_traits::{
    Curved, FrenetFrame, Heading, ParametricPath, Path, PathError, PathSegment, Point, Project,
    Tangent,
};

use crate::optimizer::{ClothoidState, Pose, rk4_step};
use crate::path_traits_impls::primitive::Vec2;
use crate::path_traits_impls::project::{coarse_project, golden_section_refine};

/// A clothoid arc with linearly varying curvature.
///
/// The curvature at arc-length `s ∈ [0, length]` is
/// `κ(s) = ks + (ke - ks) * s / length`.
#[derive(Debug, Clone, Copy)]
pub struct ClothoidArc {
    /// Starting pose (position and heading).
    pub start: Pose,
    /// Curvature at `s = 0`.
    pub ks: f64,
    /// Curvature at `s = length`.
    pub ke: f64,
    /// Total arc-length.
    pub length: f64,
    /// Accuracy knob: number of RK4 steps over the full `length`.
    ///
    /// A sample at `s` integrates with `ceil(n_steps · s / length)` steps,
    /// and [`Project`] scans `n_steps + 1` points before refining. The
    /// position error at the end of the arc falls with the fourth power of
    /// the step count; see [`DEFAULT_N_STEPS`](Self::DEFAULT_N_STEPS) for
    /// numbers. Default: [`DEFAULT_N_STEPS`](Self::DEFAULT_N_STEPS).
    pub n_steps: usize,
}

impl ClothoidArc {
    /// Default for [`n_steps`](Self::n_steps), used by [`new`](Self::new).
    ///
    /// The end-point error of RK4 depends on how far the arc turns, not on
    /// its length. For an arc turning by `Δθ = (ks + ke) · length / 2` with
    /// curvature ramping from `0`, the error relative to `length` is about:
    ///
    /// | `n_steps` | turn `π/2` | turn `π` | turn `2π` |
    /// |----------:|-----------:|---------:|----------:|
    /// | 16        | 7e-7       | 6e-7     | 1e-5      |
    /// | 64        | 3e-9       | 2e-9     | 5e-8      |
    /// | 256       | 1e-11      | 9e-12    | 2e-10     |
    ///
    /// With 256 steps a 100 m arc turning up to `2π` ends within 0.1 µm of
    /// the exact curve.
    pub const DEFAULT_N_STEPS: usize = 256;

    /// Creates an arc from `start` with curvature ramping linearly from `ks`
    /// to `ke` over `length`, using [`DEFAULT_N_STEPS`](Self::DEFAULT_N_STEPS).
    ///
    /// ```
    /// use clothoid::{ClothoidArc, Pose};
    ///
    /// let arc = ClothoidArc::new(Pose::new(0.0, 0.0, 0.0), 0.0, 0.1, 20.0).with_n_steps(64);
    /// assert_eq!(arc.n_steps, 64);
    /// ```
    #[must_use]
    pub fn new(start: Pose, ks: f64, ke: f64, length: f64) -> Self {
        Self {
            start,
            ks,
            ke,
            length,
            n_steps: Self::DEFAULT_N_STEPS,
        }
    }

    /// Returns this arc with [`n_steps`](Self::n_steps) set to `n_steps`.
    #[must_use]
    pub fn with_n_steps(self, n_steps: usize) -> Self {
        Self { n_steps, ..self }
    }

    /// Returns the end pose: position and heading at `s = length`.
    #[must_use]
    pub fn end_pose(&self) -> Pose {
        let (x, y, angle) = self.integrate_to(self.length);
        Pose::new(x, y, angle)
    }

    /// Returns `n + 1` evenly spaced points from start to end, both included.
    ///
    /// `n` counts intervals, matching `(0..=n).map(|k| length * k / n)`.
    /// The iterator steps from one point to the next, so the whole call costs
    /// `O(n + n_steps)` RK4 steps. Points agree with [`Path::sample_at`] to
    /// within the RK4 error listed at
    /// [`DEFAULT_N_STEPS`](Self::DEFAULT_N_STEPS).
    ///
    /// # Errors
    ///
    /// Returns [`PathError::Degenerate`] if the arc has a non-positive
    /// length, or if `n` is `0`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "interval counts beyond 2^53 are not sampled"
    )]
    pub fn points(
        &self,
        n: usize,
    ) -> Result<impl Iterator<Item = crate::Point2> + '_, PathError<f64>> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if n == 0 {
            return Err(PathError::degenerate("need at least one interval"));
        }
        // Step from each point to the next: O(n + n_steps) RK4 steps in
        // total, where calling `sample_at` per point costs O(n · n_steps).
        let mut state = self.start_state();
        let mut s = 0.0;
        Ok((0..=n).map(move |k| {
            // `k / n` is exactly 1 at the end, so the last point is at `length`.
            let next = self.length * (k as f64 / n as f64);
            state = self.advance(state, s, next);
            s = next;
            crate::Point2 {
                x: state.x,
                y: state.y,
            }
        }))
    }

    /// Returns evenly spaced points from start to end, both included, at
    /// most `spacing` apart.
    ///
    /// Uses `ceil(length / spacing)` intervals, so the actual spacing is
    /// `length / ceil(length / spacing)`.
    ///
    /// # Errors
    ///
    /// Returns [`PathError::Degenerate`] if the arc has a non-positive
    /// length, if `spacing` is not a positive finite number, or if
    /// `length / spacing` reaches [`MAX_INTERVALS`](Self::MAX_INTERVALS).
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "n is positive; `as` saturates, so a tiny spacing gives a huge count, never a wrap"
    )]
    pub fn samples(
        &self,
        spacing: f64,
    ) -> Result<impl Iterator<Item = crate::Point2> + '_, PathError<f64>> {
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(PathError::degenerate("spacing must be positive and finite"));
        }
        let n = (self.length / spacing).ceil();
        if n >= Self::MAX_INTERVALS as f64 {
            return Err(PathError::degenerate(
                "spacing too small for the arc length",
            ));
        }

        self.points(n as usize)
    }

    /// Bound on the intervals [`samples`](Self::samples) will produce: it
    /// yields fewer than this many.
    ///
    /// A tiny `spacing` would otherwise saturate the interval count to
    /// `usize::MAX` and yield an iterator that never finishes. Staying
    /// below `u32::MAX` keeps the `n + 1` points countable on 32-bit
    /// targets too.
    pub const MAX_INTERVALS: usize = u32::MAX as usize;

    /// Length of each spiral in a symmetric transition that turns by `turn`
    /// with tangent length `tangent_length`.
    ///
    /// A symmetric transition replaces a polygon corner by two spirals: an
    /// entry spiral with curvature ramping from `0` to `κ`, and an exit
    /// spiral ramping back to `0`. The tangent length is the distance from
    /// the corner to where the curve leaves each straight. Each spiral turns
    /// by `turn / 2`, so `κ = turn / length`.
    ///
    /// # Errors
    ///
    /// Returns [`PathError::Degenerate`] unless `|turn| < π`,
    /// `tangent_length > 0`, and both are finite.
    pub fn symmetric_spiral_length(turn: f64, tangent_length: f64) -> Result<f64, PathError<f64>> {
        if !(turn.is_finite() && turn.abs() < std::f64::consts::PI) {
            return Err(PathError::degenerate("turn must be finite with |turn| < π"));
        }
        if !(tangent_length.is_finite() && tangent_length > 0.0) {
            return Err(PathError::degenerate(
                "tangent_length must be positive and finite",
            ));
        }
        // The spiral's shape depends only on its turn: scale a unit-length one.
        let unit = Self::new(Pose::new(0.0, 0.0, 0.0), 0.0, turn, 1.0).end_pose();
        // The corner lies where the symmetry axis through the spiral's end,
        // normal to its end heading `turn / 2`, meets the incoming straight.
        let tangent_per_length = unit.x + unit.y * (turn / 2.0).tan();
        Ok(tangent_length / tangent_per_length)
    }

    /// Builds the entry and exit spirals of a symmetric transition at a
    /// polygon corner.
    ///
    /// The incoming straight reaches `vertex` with heading `heading_in`; the
    /// outgoing one leaves with heading `heading_in + turn` (positive turns
    /// left). The entry spiral starts `tangent_length` before `vertex` on
    /// the incoming straight, and the exit spiral ends `tangent_length`
    /// after it on the outgoing one, with zero curvature at both ends.
    ///
    /// ```
    /// use clothoid::prelude::*;
    ///
    /// let turn = std::f64::consts::FRAC_PI_2;
    /// let (entry, exit) =
    ///     ClothoidArc::symmetric_pair(Point2 { x: 10.0, y: 0.0 }, 0.0, turn, 4.0).unwrap();
    /// let end = exit.end_pose();
    /// assert!((end.x - 10.0).abs() < 1e-9 && (end.y - 4.0).abs() < 1e-9);
    /// assert!((end.angle - turn).abs() < 1e-12);
    /// let road: Vec<Point2> = entry.samples(0.5).unwrap().chain(exit.samples(0.5).unwrap().skip(1)).collect();
    /// ```
    ///
    /// # Errors
    ///
    /// As [`symmetric_spiral_length`](Self::symmetric_spiral_length), and
    /// also [`PathError::Degenerate`] if `vertex` or `heading_in` is not
    /// finite.
    pub fn symmetric_pair(
        vertex: crate::Point2,
        heading_in: f64,
        turn: f64,
        tangent_length: f64,
    ) -> Result<(Self, Self), PathError<f64>> {
        if !(vertex.x.is_finite() && vertex.y.is_finite() && heading_in.is_finite()) {
            return Err(PathError::degenerate(
                "vertex and heading_in must be finite",
            ));
        }

        let length = Self::symmetric_spiral_length(turn, tangent_length)?;
        let kappa = turn / length;
        let start = Pose::new(
            vertex.x - tangent_length * heading_in.cos(),
            vertex.y - tangent_length * heading_in.sin(),
            heading_in,
        );
        let entry = Self::new(start, 0.0, kappa, length);
        let exit = Self::new(entry.end_pose(), kappa, 0.0, length);
        Ok((entry, exit))
    }

    /// Returns the heading angle `θ(s)` at arc-length `s` (closed-form).
    #[inline]
    #[must_use]
    pub fn heading_at_s(&self, s: f64) -> f64 {
        if self.length == 0.0 {
            return self.start.angle;
        }
        let dk = self.ke - self.ks;
        self.start.angle + self.ks * s + 0.5 * dk * s * s / self.length
    }

    /// Returns the curvature `κ(s)` at arc-length `s` (closed-form).
    #[inline]
    #[must_use]
    pub fn curvature_at_s(&self, s: f64) -> f64 {
        if self.length == 0.0 {
            return self.ks;
        }
        self.ks + (self.ke - self.ks) * s / self.length
    }

    /// Integrates from `start` to arc-length `s` using RK4.
    fn integrate_to(&self, s_query: f64) -> (f64, f64, f64) {
        let state = self.advance(self.start_state(), 0.0, s_query);
        (state.x, state.y, state.theta)
    }

    /// The RK4 state at `s = 0`.
    fn start_state(&self) -> ClothoidState {
        ClothoidState {
            x: self.start.x,
            y: self.start.y,
            theta: self.start.angle,
        }
    }

    /// Steps `state`, the arc's state at `from`, forward to `to`.
    ///
    /// Takes `ceil(n_steps · (to − from) / length)` steps, at least one, so
    /// any span is integrated at least as finely as the whole arc. Returns
    /// `state` unchanged if `to <= from`.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "step counts are positive and far below 2^53"
    )]
    fn advance(&self, state: ClothoidState, from: f64, to: f64) -> ClothoidState {
        if to <= from {
            return state;
        }

        let n_eff = (self.n_steps as f64 * (to - from) / self.length)
            .ceil()
            .max(1.0) as usize;
        // Step manually: `integrate_clothoid` would ramp curvature over
        // `[from, to]` instead of the arc's full `[0, length]`.
        let h = (to - from) / n_eff as f64;
        (0..n_eff).fold(state, |state, step| {
            rk4_step(
                state,
                self.ks,
                self.ke,
                self.length,
                from + step as f64 * h,
                h,
            )
        })
    }
}

impl Path for ClothoidArc {
    type Point = crate::Point2;
    type Error = PathError<f64>;
    type Scalar = f64;

    fn length(&self) -> f64 {
        self.length
    }

    fn sample_at(&self, s: f64) -> Result<Self::Point, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if s < 0.0 || s > self.length {
            return Err(PathError::out_of_domain(s, self.domain()));
        }
        let (x, y, _) = self.integrate_to(s);
        Ok(crate::Point2 { x, y })
    }
}

impl ParametricPath for ClothoidArc {
    fn sample_t(&self, t: f64) -> Result<Self::Point, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(PathError::out_of_domain(t, 0.0..=1.0));
        }
        self.sample_at(t * self.length)
    }
}

impl Tangent for ClothoidArc {
    fn tangent_at(&self, s: f64) -> Result<<Self::Point as Point>::Vector, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if s < 0.0 || s > self.length {
            return Err(PathError::out_of_domain(s, self.domain()));
        }
        let theta = self.heading_at_s(s);
        Ok(Vec2::new(theta.cos(), theta.sin()))
    }
}

impl Heading for ClothoidArc {
    fn heading_at(&self, s: f64) -> Result<f64, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if s < 0.0 || s > self.length {
            return Err(PathError::out_of_domain(s, self.domain()));
        }
        Ok(self.heading_at_s(s))
    }
}

impl Curved for ClothoidArc {
    type Curvature = f64;

    fn curvature_at(&self, s: f64) -> Result<Self::Curvature, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if s < 0.0 || s > self.length {
            return Err(PathError::out_of_domain(s, self.domain()));
        }
        Ok(self.curvature_at_s(s))
    }
}

impl FrenetFrame for ClothoidArc {
    type Frame = (Vec2, Vec2);

    fn frame_at(&self, s: f64) -> Result<Self::Frame, Self::Error> {
        let t = self.tangent_at(s)?;
        let n = Vec2::new(-t.y, t.x);
        Ok((t, n))
    }
}

/// Closest-point search: a coarse scan over `n_steps + 1` samples, then a
/// golden-section refinement in the best bucket.
///
/// Limit: an arc that turns a full circle or more can pass within one
/// sample spacing of itself; the scan may then refine on the wrong loop.
impl Project for ClothoidArc {
    fn project(&self, p: Self::Point) -> Result<f64, Self::Error> {
        if self.length <= 0.0 {
            return Err(PathError::degenerate("zero-length clothoid arc"));
        }
        if self.n_steps == 0 {
            return Err(PathError::degenerate("n_steps must be > 0"));
        }

        let (_best_s, _, bucket_lo, bucket_hi) = coarse_project(self, p, self.n_steps)?;

        let tol = self.length / (self.n_steps as f64) * 0.01;
        let (s_refined, _) = golden_section_refine(self, p, bucket_lo, bucket_hi, tol)?;

        Ok(s_refined.clamp(0.0, self.length))
    }
}

impl PathSegment for ClothoidArc {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::integrate_clothoid;

    fn make_arc() -> ClothoidArc {
        ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: 0.0,
            ke: 1.0,
            length: 5.0,
            n_steps: 256,
        }
    }

    #[test]
    fn clothoid_arc_start() {
        let arc = make_arc();
        let pt = arc.sample_at(0.0).unwrap();
        assert!((pt.x - 0.0).abs() < 1e-10);
        assert!((pt.y - 0.0).abs() < 1e-10);
    }

    #[test]
    fn clothoid_arc_end_matches_integrate() {
        let arc = make_arc();
        let pt = arc.sample_at(arc.length).unwrap();
        let states = integrate_clothoid(
            arc.start.x,
            arc.start.y,
            arc.start.angle,
            arc.ks,
            arc.ke,
            arc.length,
            4096,
        );
        let last: &ClothoidState = states.last().unwrap();
        assert!((pt.x - last.x).abs() < 1e-6);
        assert!((pt.y - last.y).abs() < 1e-6);
    }

    /// Regression: partial samples must use the curvature ramp of the full
    /// arc, not one compressed to `[0, s]`.
    #[test]
    fn clothoid_arc_partial_samples_match_full_integration() {
        let arc = make_arc();
        let n = 4096;
        let states = integrate_clothoid(
            arc.start.x,
            arc.start.y,
            arc.start.angle,
            arc.ks,
            arc.ke,
            arc.length,
            n,
        );
        for i in [n / 4, n / 2, 3 * n / 4] {
            let s = arc.length * i as f64 / n as f64;
            let pt = arc.sample_at(s).unwrap();
            let expected = states[i];
            assert!(
                (pt.x - expected.x).abs() < 1e-6 && (pt.y - expected.y).abs() < 1e-6,
                "s={s}: got ({}, {}), expected ({}, {})",
                pt.x,
                pt.y,
                expected.x,
                expected.y
            );
        }
    }

    #[test]
    fn clothoid_arc_straight_line() {
        let arc = ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: 0.0,
            ke: 0.0,
            length: 5.0,
            n_steps: 256,
        };
        let pt = arc.sample_at(5.0).unwrap();
        assert!((pt.x - 5.0).abs() < 1e-6);
        assert!(pt.y.abs() < 1e-6);
    }

    #[test]
    fn clothoid_arc_constant_curvature_heading() {
        let k = 0.5;
        let len = std::f64::consts::PI;
        let arc = ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: k,
            ke: k,
            length: len,
            n_steps: 512,
        };
        let expected_theta = k * len;
        assert!((arc.heading_at_s(len) - expected_theta).abs() < 1e-10);
    }

    #[test]
    fn clothoid_arc_linear_curvature() {
        let arc = make_arc();
        let k0 = arc.curvature_at_s(0.0);
        let k1 = arc.curvature_at_s(arc.length);
        let kmid = arc.curvature_at_s(arc.length / 2.0);
        assert!((k0 - 0.0).abs() < 1e-10);
        assert!((k1 - 1.0).abs() < 1e-10);
        assert!((kmid - 0.5).abs() < 1e-10);
    }

    #[test]
    fn clothoid_arc_heading_closed_form() {
        let arc = make_arc();
        for s_val in [0.0, 1.0, 2.5, 5.0] {
            let h = arc.heading_at(s_val).unwrap();
            let expected = arc.heading_at_s(s_val);
            assert!((h - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn clothoid_arc_tangent_unit_length() {
        let arc = make_arc();
        for s_val in [0.0, 1.0, 2.5, 5.0] {
            let t = arc.tangent_at(s_val).unwrap();
            let len = (t.x * t.x + t.y * t.y).sqrt();
            assert!((len - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn clothoid_arc_frenet_frame_orthonormal() {
        let arc = make_arc();
        for s_val in [0.0, 2.5, 5.0] {
            let (t, n) = arc.frame_at(s_val).unwrap();
            assert!((t.dot(t) - 1.0).abs() < 1e-10);
            assert!((n.dot(n) - 1.0).abs() < 1e-10);
            assert!((t.dot(n)).abs() < 1e-10);
        }
    }

    #[test]
    fn clothoid_arc_out_of_domain() {
        let arc = make_arc();
        assert!(arc.sample_at(-0.1).is_err());
        assert!(arc.sample_at(5.1).is_err());
    }

    #[test]
    fn clothoid_arc_project_recovers_s() {
        let arc = ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: 0.0,
            ke: 1.0,
            length: 5.0,
            n_steps: 512,
        };
        let target_s = 2.5;
        let pt = arc.sample_at(target_s).unwrap();
        let heading = arc.heading_at(target_s).unwrap();
        let normal = Vec2::new(-heading.sin(), heading.cos());
        let offset = crate::Point2 {
            x: pt.x + normal.x * 0.1,
            y: pt.y + normal.y * 0.1,
        };
        let s = arc.project(offset).unwrap();
        let tol = arc.length / (arc.n_steps as f64) * 3.0;
        assert!(
            (s - target_s).abs() < tol,
            "project s={s} expected near {target_s}"
        );
    }

    #[test]
    fn clothoid_arc_degenerate_project() {
        let arc = ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: 0.0,
            ke: 1.0,
            length: 0.0,
            n_steps: 256,
        };
        let p = crate::Point2 { x: 1.0, y: 0.0 };
        assert!(arc.project(p).is_err());
    }

    #[test]
    fn clothoid_arc_parametric() {
        let arc = make_arc();
        let pt_half_t = arc.sample_t(0.5).unwrap();
        let pt_half_s = arc.sample_at(2.5).unwrap();
        assert!((pt_half_t.x - pt_half_s.x).abs() < 1e-6);
        assert!((pt_half_t.y - pt_half_s.y).abs() < 1e-6);
    }

    #[test]
    fn clothoid_arc_curvature_impl_at() {
        let arc = make_arc();
        for s_val in [0.0, 1.0, 2.5, 5.0] {
            let k_impl = arc.curvature_at(s_val).unwrap();
            let k_direct = arc.curvature_at_s(s_val);
            assert!((k_impl - k_direct).abs() < 1e-10);
        }
    }

    /// Pins the error table in the docs of `DEFAULT_N_STEPS`.
    #[test]
    fn clothoid_arc_error_table() {
        let cases = [
            (std::f64::consts::FRAC_PI_2, [7e-7, 3e-9, 1e-11]),
            (std::f64::consts::PI, [6e-7, 2e-9, 9e-12]),
            (std::f64::consts::TAU, [1e-5, 5e-8, 2e-10]),
        ];
        for (turn, errors) in cases {
            let arc = ClothoidArc::new(Pose::new(0.0, 0.0, 0.0), 0.0, 2.0 * turn, 1.0);
            let exact = arc.with_n_steps(1 << 16).end_pose();
            for (n, expected) in [16, 64, 256].into_iter().zip(errors) {
                let end = arc.with_n_steps(n).end_pose();
                let error = (end.x - exact.x).hypot(end.y - exact.y);
                assert!(
                    error < 1.5 * expected && error > expected / 3.0,
                    "turn {turn}, n_steps {n}: error {error:e}, documented {expected:e}"
                );
            }
        }
    }

    #[test]
    fn clothoid_arc_new_uses_default_steps() {
        let arc = ClothoidArc::new(Pose::new(1.0, 2.0, 0.3), 0.1, 0.2, 7.0);
        assert_eq!(arc.n_steps, ClothoidArc::DEFAULT_N_STEPS);
        assert_eq!(arc.with_n_steps(8).n_steps, 8);
    }

    #[test]
    fn clothoid_arc_points_are_even_and_include_ends() {
        let arc = make_arc();
        // `make_arc` turns 2.5 rad with 256 steps: under 1e-11 · length per
        // the `DEFAULT_N_STEPS` table, so two results differ by less than this.
        let tol = 1e-10 * arc.length;
        let points: Vec<_> = arc.points(10).unwrap().collect();
        assert_eq!(points.len(), 11);
        for (k, p) in points.iter().enumerate() {
            let expected = arc.sample_at(arc.length * k as f64 / 10.0).unwrap();
            assert!(
                (p.x - expected.x).hypot(p.y - expected.y) < tol,
                "k={k}: got {p:?}, expected {expected:?}"
            );
        }

        // `0.1 * 3.0 / 3.0` overshoots 0.1; the last point must still be the end.
        let short = ClothoidArc { length: 0.1, ..arc };
        let last = short.points(3).unwrap().last().unwrap();
        let exact = short.with_n_steps(1 << 16).end_pose();
        assert!((last.x - exact.x).hypot(last.y - exact.y) < 1e-10 * short.length);

        assert!(arc.points(0).is_err());
        assert!(ClothoidArc { length: 0.0, ..arc }.points(4).is_err());
    }

    /// Each interval gets `ceil(n_steps · interval / length)` steps, so
    /// `points` never integrates more coarsely than one pass over the arc.
    ///
    /// With 4 intervals on a 16-step arc, `points` walks the same 16-step
    /// grid as [`ClothoidArc::end_pose`], so their errors match. Taking one
    /// step per interval instead would make the error about `4⁴ = 256`
    /// times larger.
    #[test]
    fn clothoid_arc_points_no_worse_than_one_pass() {
        let coarse = make_arc().with_n_steps(16);
        let exact = coarse.with_n_steps(1 << 16).end_pose();
        let one_pass = coarse.end_pose();
        let one_pass_error = (one_pass.x - exact.x).hypot(one_pass.y - exact.y);

        let last = coarse.points(4).unwrap().last().unwrap();
        let error = (last.x - exact.x).hypot(last.y - exact.y);
        assert!(
            error <= 1.01 * one_pass_error,
            "points(4) error {error:e} exceeds one-pass error {one_pass_error:e}"
        );
    }

    #[test]
    fn clothoid_arc_samples_spacing() {
        let arc = make_arc();
        assert_eq!(arc.samples(0.5).unwrap().count(), 11);
        assert_eq!(arc.samples(0.49).unwrap().count(), 12);
        assert_eq!(arc.samples(10.0).unwrap().count(), 2);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-19, 1e-300] {
            assert!(arc.samples(bad).is_err(), "spacing {bad}");
        }
    }

    #[test]
    fn clothoid_arc_symmetric_pair_closes_corner() {
        let vertex = crate::Point2 { x: 3.0, y: -2.0 };
        let heading_in = 0.7;
        let tangent_length = 12.0;
        for turn in [1.2, -1.2, 0.05, -3.0, 0.0] {
            let (entry, exit) =
                ClothoidArc::symmetric_pair(vertex, heading_in, turn, tangent_length).unwrap();
            let start = entry.start;
            assert!((start.x - (vertex.x - tangent_length * heading_in.cos())).abs() < 1e-12);
            assert!((start.y - (vertex.y - tangent_length * heading_in.sin())).abs() < 1e-12);
            assert_eq!(entry.ks, 0.0);
            assert_eq!(exit.ke, 0.0);
            assert_eq!(entry.ke, exit.ks);
            assert_eq!(entry.length, exit.length);

            let heading_out = heading_in + turn;
            let end = exit.end_pose();
            let ex = vertex.x + tangent_length * heading_out.cos();
            let ey = vertex.y + tangent_length * heading_out.sin();
            assert!(
                (end.x - ex).abs() < 1e-8 && (end.y - ey).abs() < 1e-8,
                "turn {turn}: end ({}, {}), expected ({ex}, {ey})",
                end.x,
                end.y
            );
            assert!((end.angle - heading_out).abs() < 1e-12);
        }
    }

    #[test]
    fn clothoid_arc_symmetric_pair_rejects_non_finite_corner() {
        let ok = crate::Point2 { x: 0.0, y: 0.0 };
        let bad = crate::Point2 {
            x: f64::NAN,
            y: 0.0,
        };
        assert!(ClothoidArc::symmetric_pair(bad, 0.0, 1.0, 5.0).is_err());
        for heading in [f64::NAN, f64::INFINITY] {
            assert!(ClothoidArc::symmetric_pair(ok, heading, 1.0, 5.0).is_err());
        }
    }

    /// Near `|turn| = π` the spiral gets short but its length stays positive:
    /// `x₁ > 0` and `y₁ · tan(turn / 2) ≥ 0` for either sign of `turn`.
    #[test]
    fn clothoid_arc_symmetric_spiral_length_positive_near_pi() {
        let pi = std::f64::consts::PI;
        for turn in [pi - 1e-3, pi - 1e-9, -(pi - 1e-9)] {
            let l = ClothoidArc::symmetric_spiral_length(turn, 5.0).unwrap();
            assert!(l > 0.0 && l.is_finite(), "turn {turn}: length {l}");
        }
    }

    #[test]
    fn clothoid_arc_symmetric_spiral_length_limits() {
        // No turn: two straights, each as long as the tangent.
        let l = ClothoidArc::symmetric_spiral_length(0.0, 5.0).unwrap();
        assert!((l - 5.0).abs() < 1e-12);
        // Mirrored turns need the same length.
        let left = ClothoidArc::symmetric_spiral_length(1.0, 5.0).unwrap();
        let right = ClothoidArc::symmetric_spiral_length(-1.0, 5.0).unwrap();
        assert!((left - right).abs() < 1e-12);

        let pi = std::f64::consts::PI;
        for (turn, tangent) in [
            (pi, 1.0),
            (-pi, 1.0),
            (f64::NAN, 1.0),
            (1.0, 0.0),
            (1.0, -1.0),
            (1.0, f64::INFINITY),
        ] {
            assert!(
                ClothoidArc::symmetric_spiral_length(turn, tangent).is_err(),
                "turn {turn}, tangent {tangent}"
            );
        }
    }
}
