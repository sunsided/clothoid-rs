//! Swept-footprint collision checks against convex obstacles.
//!
//! A vehicle with a disk footprint of radius `r` follows a path. The area it
//! sweeps is enclosed piece by piece in [`Zonotope`]s (a center plus a few
//! direction vectors, see the [`polyzonotope`] crate), which can then be
//! tested against obstacle [`Polytope`]s.
//!
//! ## Enclosure
//!
//! On a piece of length `h` whose heading stays within `φ ± w/2`
//! (`w ≤ π/2`, enforced by subdividing), every point lies in the box
//! `[0, h] × [-h·sin(w/2), h·sin(w/2)]` spanned along `φ` and its normal from
//! the piece's start point. Growing that box by `r` in both directions covers
//! the disk footprint. Straight segments have `w = 0`, so their enclosure is
//! the segment grown by `r`.
//!
//! The heading on a clothoid is a closed-form quadratic, so its range is
//! exact. The piece start points come from the same RK4 integration as
//! [`Path::sample_at`](path_traits::Path::sample_at); that integration error
//! and `f64` rounding are not enclosed. A [`Intersection::Disjoint`] answer
//! is therefore a proof only up to those errors.
//!
//! Needs the `collision` feature (Rust 1.89, the MSRV of `polyzonotope`).

use std::f64::consts::FRAC_PI_2;

use polyzonotope::nalgebra::{DMatrix, DVector};
pub use polyzonotope::{FactorId, Intersection, Polytope, SparsePolyZonotope, Zonotope};

use crate::optimizer::Pose;
use crate::path_traits_impls::{ArcSegment, ClothoidArc, ClothoidPath, LinearSegment};

/// Re-exported so callers build obstacles with matching crate versions.
///
/// This is the `nalgebra` that `polyzonotope` re-exports, so it always
/// matches the version its types are built on.
pub use polyzonotope::nalgebra;
/// Re-exported so callers build obstacles with matching crate versions.
pub use polyzonotope;

/// Things whose swept footprint can be enclosed in zonotopes.
pub trait SweptVolume {
    /// Zonotopes whose union covers every point within `radius` of the path.
    ///
    /// Pieces are at most `max_piece_len` long (and short enough that the
    /// heading turns by at most π/2), so smaller values give tighter sets.
    ///
    /// # Panics
    ///
    /// Panics if `max_piece_len` is not positive or `radius` is negative.
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope>;

    /// Whether the swept footprint meets `obstacle`.
    ///
    /// `Disjoint` only if every piece is proven disjoint; `Intersects` if any
    /// piece intersects; `Unknown` otherwise. `max_splits` is the split budget
    /// per piece, see [`Zonotope::intersection`].
    fn intersection(
        &self,
        obstacle: &Polytope,
        radius: f64,
        max_piece_len: f64,
        max_splits: usize,
    ) -> Intersection {
        let mut all_disjoint = true;
        for z in self.swept_zonotopes(radius, max_piece_len) {
            match z.intersection(obstacle, max_splits) {
                Intersection::Intersects => return Intersection::Intersects,
                Intersection::Unknown => all_disjoint = false,
                Intersection::Disjoint => {}
            }
        }
        if all_disjoint {
            Intersection::Disjoint
        } else {
            Intersection::Unknown
        }
    }
}

/// Validates the shared arguments of [`SweptVolume::swept_zonotopes`].
fn check_args(radius: f64, max_piece_len: f64) {
    assert!(max_piece_len > 0.0, "max_piece_len must be positive");
    assert!(radius >= 0.0, "radius must not be negative");
}

/// Encloses one piece: start point `p0`, length `h`, heading in `[lo, hi]`.
fn piece_zonotope(p0: (f64, f64), h: f64, lo: f64, hi: f64, radius: f64) -> Zonotope {
    let phi = 0.5 * (lo + hi);
    let half_w = 0.5 * (hi - lo);
    let (e_y, e_x) = phi.sin_cos();
    let along = 0.5 * h + radius;
    let across = h * half_w.sin() + radius;
    let center = DVector::from_vec(vec![p0.0 + 0.5 * h * e_x, p0.1 + 0.5 * h * e_y]);
    let generators = DMatrix::from_column_slice(
        2,
        2,
        &[along * e_x, along * e_y, -across * e_y, across * e_x],
    );
    Zonotope::new(center, generators)
}

/// Number of pieces so that each is at most `max_len` long.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn piece_count(length: f64, max_len: f64) -> usize {
    ((length / max_len).ceil() as usize).max(1)
}

impl SweptVolume for LinearSegment {
    #[allow(clippy::cast_precision_loss)]
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope> {
        check_args(radius, max_piece_len);
        // w = 0 is exact on any length; pieces keep sets with an uncertain
        // start (see `UncertainSweep`) refinable.
        let len = self.length.max(0.0);
        let n = piece_count(len, max_piece_len);
        let h = len / n as f64;
        let a = self.start.angle;
        let (dy, dx) = a.sin_cos();
        (0..n)
            .map(|i| {
                let s0 = i as f64 * h;
                let p0 = (self.start.x + s0 * dx, self.start.y + s0 * dy);
                piece_zonotope(p0, h, a, a, radius)
            })
            .collect()
    }
}

impl SweptVolume for ClothoidArc {
    #[allow(clippy::cast_precision_loss)]
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope> {
        check_args(radius, max_piece_len);
        if self.length <= 0.0 {
            let a = self.start.angle;
            return vec![piece_zonotope(
                (self.start.x, self.start.y),
                0.0,
                a,
                a,
                radius,
            )];
        }

        // |κ| peaks at an end (κ is linear); keep the turn per piece ≤ π/2.
        let k_max = self.ks.abs().max(self.ke.abs());
        let max_len = if k_max > 0.0 {
            max_piece_len.min(FRAC_PI_2 / k_max)
        } else {
            max_piece_len
        };
        let n = piece_count(self.length, max_len);
        let h = self.length / n as f64;

        let mut out = Vec::with_capacity(n);
        let mut pose = self.start;
        for i in 0..n {
            let s0 = i as f64 * h;
            let s1 = s0 + h;
            let (lo, hi) = self.heading_range(s0, s1);
            out.push(piece_zonotope((pose.x, pose.y), h, lo, hi, radius));
            pose = self.pose_after(pose, s0, h);
        }
        out
    }
}

impl ClothoidArc {
    /// Exact heading range over `[s0, s1]`: the quadratic `θ(s)` peaks at an
    /// end or where `κ(s) = 0`.
    fn heading_range(&self, s0: f64, s1: f64) -> (f64, f64) {
        let mut lo = self.heading_at_s(s0).min(self.heading_at_s(s1));
        let mut hi = self.heading_at_s(s0).max(self.heading_at_s(s1));
        let dk = self.ke - self.ks;
        if dk != 0.0 {
            let s_star = -self.ks * self.length / dk;
            if s0 < s_star && s_star < s1 {
                let t = self.heading_at_s(s_star);
                lo = lo.min(t);
                hi = hi.max(t);
            }
        }
        (lo, hi)
    }

    /// Integrates from `pose` at arc length `s0` over `h` with RK4, using at
    /// least as many steps per length as `n_steps` gives the whole arc.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn pose_after(&self, pose: Pose, s0: f64, h: f64) -> Pose {
        let steps = ((self.n_steps.max(1) as f64 * h / self.length).ceil() as usize).max(1);
        let dh = h / steps as f64;
        let mut st = crate::optimizer::ClothoidState {
            x: pose.x,
            y: pose.y,
            theta: pose.angle,
        };
        for k in 0..steps {
            st = crate::optimizer::rk4_step(
                st,
                self.ks,
                self.ke,
                self.length,
                s0 + k as f64 * dh,
                dh,
            );
        }
        Pose::new(st.x, st.y, st.theta)
    }
}

impl SweptVolume for ArcSegment {
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope> {
        match self {
            ArcSegment::Linear(s) => s.swept_zonotopes(radius, max_piece_len),
            ArcSegment::Clothoid(a) => a.swept_zonotopes(radius, max_piece_len),
        }
    }
}

impl SweptVolume for ClothoidPath {
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope> {
        use path_traits::SegmentedPath;
        self.segments()
            .flat_map(|s| s.swept_zonotopes(radius, max_piece_len))
            .collect()
    }
}

/// Half-widths of the uncertainty in a path's start pose.
///
/// The true start is `(x + dx·αx, y + dy·αy, θ + dtheta·αθ)` for some
/// `αx, αy, αθ ∈ [-1, 1]`, where `(x, y, θ)` is the path's nominal start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseUncertainty {
    /// Half-width of the x uncertainty.
    pub dx: f64,
    /// Half-width of the y uncertainty.
    pub dy: f64,
    /// Half-width of the heading uncertainty, in radians.
    pub dtheta: f64,
}

/// Swept-footprint checks when the start pose is only known up to a
/// [`PoseUncertainty`].
///
/// The path shape is fixed, so an uncertain start moves the whole path
/// rigidly: shifted by `(dx·αx, dy·αy)` and rotated about its start by
/// `φ = dtheta·αθ`. Each nominal piece from [`SweptVolume::swept_zonotopes`]
/// becomes a [`SparsePolyZonotope`] whose dependent factors `αx, αy, αθ` are
/// shared by all pieces of one call. The rotation uses the Taylor
/// polynomials `cos φ ≈ 1 − φ²/2` and `sin φ ≈ φ − φ³/6`; their remainders
/// (`|φ|⁴/24`, `|φ|⁵/120`) and the rotation of the piece's own extent
/// (`‖R(φ) − I‖ = 2·sin(|φ|/2)`) are enclosed by independent generators.
/// Tight for small `dtheta`, sound for any.
pub trait UncertainSweep: SweptVolume {
    /// The nominal start pose; the rotation pivots about its position.
    fn start_pose(&self) -> Pose;

    /// Sparse polynomial zonotopes whose union covers every point within
    /// `radius` of the path, for every start pose allowed by `u`.
    ///
    /// # Panics
    ///
    /// Panics if `max_piece_len` is not positive, or if `radius` or a
    /// half-width in `u` is negative.
    fn swept_polyzonotopes(
        &self,
        u: &PoseUncertainty,
        radius: f64,
        max_piece_len: f64,
    ) -> Vec<SparsePolyZonotope> {
        assert!(
            u.dx >= 0.0 && u.dy >= 0.0 && u.dtheta >= 0.0,
            "uncertainty half-widths must not be negative"
        );
        let start = self.start_pose();
        let ids = FactorId::fresh_n(3);
        self.swept_zonotopes(radius, max_piece_len)
            .iter()
            .map(|z| uncertain_piece(z, (start.x, start.y), u, &ids))
            .collect()
    }

    /// Whether the swept footprint meets `obstacle` for some allowed start
    /// pose. Aggregated over pieces like [`SweptVolume::intersection`]:
    /// `Disjoint` means no allowed start pose leads into the obstacle.
    fn intersection_uncertain(
        &self,
        obstacle: &Polytope,
        u: &PoseUncertainty,
        radius: f64,
        max_piece_len: f64,
        max_splits: usize,
    ) -> Intersection {
        let mut all_disjoint = true;
        for pz in self.swept_polyzonotopes(u, radius, max_piece_len) {
            match pz.intersection(obstacle, max_splits) {
                Intersection::Intersects => return Intersection::Intersects,
                Intersection::Unknown => all_disjoint = false,
                Intersection::Disjoint => {}
            }
        }
        if all_disjoint {
            Intersection::Disjoint
        } else {
            Intersection::Unknown
        }
    }
}

/// Lifts a nominal piece `z = c + G·β` to the set
/// `pivot + (dx·αx, dy·αy) + R(dtheta·αθ)·(c − pivot + G·β)`.
fn uncertain_piece(
    z: &Zonotope,
    pivot: (f64, f64),
    u: &PoseUncertainty,
    ids: &[FactorId],
) -> SparsePolyZonotope {
    let c = z.center();
    let g = z.generators();
    let v = (c[0] - pivot.0, c[1] - pivot.1);
    let jv = (-v.1, v.0);
    let d = u.dtheta;

    // Dependent part: shift, then the Taylor terms of R(φ)·v in αθ.
    let dep: [((f64, f64), [u32; 3]); 5] = [
        ((u.dx, 0.0), [1, 0, 0]),
        ((0.0, u.dy), [0, 1, 0]),
        ((d * jv.0, d * jv.1), [0, 0, 1]),
        ((-0.5 * d * d * v.0, -0.5 * d * d * v.1), [0, 0, 2]),
        (
            (-d.powi(3) / 6.0 * jv.0, -d.powi(3) / 6.0 * jv.1),
            [0, 0, 3],
        ),
    ];
    let dep_g = DMatrix::from_fn(
        2,
        dep.len(),
        |r, k| if r == 0 { dep[k].0.0 } else { dep[k].0.1 },
    );
    let dep_e = DMatrix::from_fn(3, dep.len(), |r, k| dep[k].1[r]);

    // Independent part: the piece extent G·β, plus a box covering
    // (R(φ) − I)·G·β and the Taylor remainder applied to v.
    let extent: f64 = g.column_iter().map(|col| col.norm()).sum();
    let v_norm = v.0.hypot(v.1);
    let slack = 2.0 * (0.5 * d).sin() * extent + (d.powi(4) / 24.0 + d.powi(5) / 120.0) * v_norm;
    let mut gi = DMatrix::zeros(2, g.ncols() + 2);
    gi.columns_mut(0, g.ncols()).copy_from(g);
    gi[(0, g.ncols())] = slack;
    gi[(1, g.ncols() + 1)] = slack;

    SparsePolyZonotope::new(c.clone(), dep_g, gi, dep_e, ids.to_vec())
        .expect("shapes are fixed by construction")
}

impl UncertainSweep for LinearSegment {
    fn start_pose(&self) -> Pose {
        self.start
    }
}

impl UncertainSweep for ClothoidArc {
    fn start_pose(&self) -> Pose {
        self.start
    }
}

impl UncertainSweep for ArcSegment {
    fn start_pose(&self) -> Pose {
        match self {
            ArcSegment::Linear(s) => s.start,
            ArcSegment::Clothoid(a) => a.start,
        }
    }
}

impl UncertainSweep for ClothoidPath {
    fn start_pose(&self) -> Pose {
        use path_traits::SegmentedPath;
        self.segments()
            .next()
            .map_or(Pose::new(0.0, 0.0, 0.0), UncertainSweep::start_pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyzonotope::{Interval, IntervalBox};

    /// Axis-aligned box obstacle.
    fn obstacle(x0: f64, x1: f64, y0: f64, y1: f64) -> Polytope {
        Polytope::from_box(&IntervalBox(vec![
            Interval::new(x0, x1),
            Interval::new(y0, y1),
        ]))
    }

    fn quarter_turn() -> ClothoidPath {
        // Straight 2, then a clothoid turning left, then straight 2.
        ClothoidPath::from_params(&[2.0, 0.0, 1.0, 1.5, 2.0], 1, Pose::new(0.0, 0.0, 0.0), 128)
    }

    #[test]
    fn far_obstacle_is_disjoint() {
        let path = quarter_turn();
        let r = path.intersection(&obstacle(10.0, 11.0, -5.0, -4.0), 0.3, 0.25, 8);
        assert_eq!(r, Intersection::Disjoint);
    }

    #[test]
    fn obstacle_on_path_intersects() {
        let path = quarter_turn();
        let r = path.intersection(&obstacle(0.9, 1.1, -0.1, 0.1), 0.3, 0.25, 8);
        assert_eq!(r, Intersection::Intersects);
    }

    #[test]
    fn footprint_radius_matters() {
        // Obstacle 0.5 to the right of the first straight.
        let obs = obstacle(0.5, 1.5, -1.0, -0.5);
        let path = quarter_turn();
        assert_eq!(
            path.intersection(&obs, 0.2, 0.25, 8),
            Intersection::Disjoint
        );
        assert_ne!(
            path.intersection(&obs, 0.8, 0.25, 8),
            Intersection::Disjoint
        );
    }

    #[test]
    fn zero_uncertainty_matches_nominal() {
        let path = quarter_turn();
        let u = PoseUncertainty::default();
        let far = obstacle(10.0, 11.0, -5.0, -4.0);
        let near = obstacle(0.9, 1.1, -0.1, 0.1);
        assert_eq!(
            path.intersection_uncertain(&far, &u, 0.3, 0.25, 8),
            Intersection::Disjoint
        );
        assert_eq!(
            path.intersection_uncertain(&near, &u, 0.3, 0.25, 8),
            Intersection::Intersects
        );
    }

    #[test]
    fn heading_uncertainty_reaches_side_obstacle() {
        // 0.6 to the side, 5 ahead of a straight line: clear nominally,
        // reachable with ±0.2 rad of heading error (5·sin 0.2 ≈ 0.99).
        let line = LinearSegment {
            start: Pose::new(0.0, 0.0, 0.0),
            length: 6.0,
        };
        let obs = obstacle(4.8, 5.2, 0.6, 1.0);
        let none = PoseUncertainty::default();
        let some = PoseUncertainty {
            dtheta: 0.2,
            ..none
        };
        assert_eq!(
            line.intersection_uncertain(&obs, &none, 0.1, 0.5, 16),
            Intersection::Disjoint
        );
        assert_eq!(
            line.intersection_uncertain(&obs, &some, 0.1, 0.5, 16),
            Intersection::Intersects
        );
    }

    #[test]
    fn large_heading_error_stays_covered() {
        // Lever 10, heading off by a full radian: the cubic Taylor terms
        // miss the true end (10·cos 1, 10·sin 1) by ~0.4 without the remainder.
        let line = LinearSegment {
            start: Pose::new(0.0, 0.0, 0.0),
            length: 10.0,
        };
        let (y, x) = 1.0f64.sin_cos();
        let end = obstacle(
            10.0 * x - 1e-6,
            10.0 * x + 1e-6,
            10.0 * y - 1e-6,
            10.0 * y + 1e-6,
        );
        let u = PoseUncertainty {
            dtheta: 1.0,
            ..PoseUncertainty::default()
        };
        assert_ne!(
            line.intersection_uncertain(&end, &u, 0.0, 0.1, 4),
            Intersection::Disjoint
        );
    }

    #[test]
    fn position_uncertainty_reaches_side_obstacle() {
        let line = LinearSegment {
            start: Pose::new(0.0, 0.0, 0.0),
            length: 6.0,
        };
        let obs = obstacle(2.0, 3.0, 0.6, 1.0);
        let u = PoseUncertainty {
            dy: 0.6,
            ..PoseUncertainty::default()
        };
        assert_eq!(
            line.intersection_uncertain(&obs, &u, 0.1, 0.5, 16),
            Intersection::Intersects
        );
        let small = PoseUncertainty {
            dy: 0.3,
            ..PoseUncertainty::default()
        };
        assert_eq!(
            line.intersection_uncertain(&obs, &small, 0.1, 0.5, 16),
            Intersection::Disjoint
        );
    }

    #[test]
    fn pieces_respect_turn_limit() {
        // κ = 4 over length 2 turns 8 rad: needs at least 8 / (π/2) ≈ 5.1 → 6 pieces.
        let arc = ClothoidArc {
            start: Pose::new(0.0, 0.0, 0.0),
            ks: 4.0,
            ke: 4.0,
            length: 2.0,
            n_steps: 64,
        };
        assert!(arc.swept_zonotopes(0.0, 10.0).len() >= 6);
    }
}
