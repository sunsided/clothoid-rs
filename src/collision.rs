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

use nalgebra::{DMatrix, DVector};
pub use polyzonotope::{Intersection, Polytope, Zonotope};

use crate::optimizer::Pose;
use crate::path_traits_impls::{ArcSegment, ClothoidArc, ClothoidPath, LinearSegment};

/// Re-exported so callers build obstacles with matching crate versions.
pub use nalgebra;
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
    fn swept_zonotopes(&self, radius: f64, max_piece_len: f64) -> Vec<Zonotope> {
        check_args(radius, max_piece_len);
        // A straight segment is one piece regardless of length: w = 0 is exact.
        let a = self.start.angle;
        vec![piece_zonotope(
            (self.start.x, self.start.y),
            self.length.max(0.0),
            a,
            a,
            radius,
        )]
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
