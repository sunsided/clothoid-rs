//! Property-based tests for the numeric core: angle wrapping, the Jacobi
//! eigensolver, path evaluation, the symmetry mirror and arc projection.

#![allow(clippy::cast_precision_loss)]

use std::f64::consts::PI;

use clothoid::optimizer::{
    Lcg, PlanObjective, Pose, SymmetryMode, angle_diff, eval_path, eval_path_end, jacobi_eigen,
};
use proptest::prelude::*;

/// One clothoid block: `(l, ks, ke, clen)` with moderate values.
fn block() -> impl Strategy<Value = (f64, f64, f64, f64)> {
    (0.0..3.0, -2.0..2.0, -2.0..2.0, 0.01..3.0f64)
}

/// A full parameter vector for `n` clothoids (`4n + 1` values).
fn params(max_n: usize) -> impl Strategy<Value = (usize, Vec<f64>)> {
    (1..=max_n).prop_flat_map(|n| {
        (prop::collection::vec(block(), n), 0.0..3.0f64).prop_map(move |(blocks, tail)| {
            let mut p: Vec<f64> = blocks
                .into_iter()
                .flat_map(|(l, ks, ke, c)| [l, ks, ke, c])
                .collect();
            p.push(tail);
            (n, p)
        })
    })
}

/// Builds the point mirror of a parameter vector (reverse order, `(ks, ke)`
/// → `(-ke, -ks)`, straights reversed).
fn mirror(p: &[f64], n: usize) -> Vec<f64> {
    let mut m = vec![0.0; p.len()];
    for i in 0..=n {
        m[4 * i] = p[4 * (n - i)];
    }
    for i in 0..n {
        let src = 4 * (n - 1 - i);
        m[4 * i + 1] = -p[src + 2];
        m[4 * i + 2] = -p[src + 1];
        m[4 * i + 3] = p[src + 3];
    }
    m
}

proptest! {
    #[test]
    fn angle_diff_is_wrapped_and_equivalent(a in -100.0..100.0f64, b in -100.0..100.0f64) {
        let d = angle_diff(a, b);
        prop_assert!(d > -PI && d <= PI, "d = {d}");
        let k = ((a - b - d) / (2.0 * PI)).round();
        prop_assert!((a - b - d - k * 2.0 * PI).abs() < 1e-9);
    }

    #[test]
    fn lcg_stays_in_unit_interval(seed in any::<u64>()) {
        let mut lcg = Lcg::new(seed);
        for _ in 0..64 {
            let v = lcg.next_val();
            prop_assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn jacobi_reconstructs_symmetric_matrices(
        (n, upper) in (1..=6usize).prop_flat_map(|n| (Just(n), prop::collection::vec(-5.0..5.0f64, n * (n + 1) / 2)))
    ) {
        let mut a = vec![0.0; n * n];
        let mut it = upper.iter();
        for i in 0..n {
            for j in i..n {
                let v = *it.next().unwrap();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let orig = a.clone();
        let mut e = vec![0.0; n];
        let mut v = vec![0.0; n * n];
        jacobi_eigen(&mut a, n, &mut e, &mut v, 100);
        for i in 0..n {
            for j in 0..n {
                let rec: f64 = (0..n).map(|k| v[i * n + k] * e[k] * v[j * n + k]).sum();
                prop_assert!((rec - orig[i * n + j]).abs() < 1e-8, "A[{i}][{j}]: {rec} vs {}", orig[i * n + j]);
                let dot: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                prop_assert!((dot - want).abs() < 1e-8, "V not orthonormal");
            }
        }
    }

    #[test]
    fn eval_path_end_matches_eval_path((n, p) in params(4), x in -10.0..10.0f64, y in -10.0..10.0f64, th in -PI..PI) {
        let start = Pose::new(x, y, th);
        let last = *eval_path(&p, n, &start, 20).last().unwrap();
        let end = eval_path_end(&p, n, &start, 20);
        prop_assert_eq!(last.x.to_bits(), end.x.to_bits());
        prop_assert_eq!(last.y.to_bits(), end.y.to_bits());
        prop_assert_eq!(last.theta.to_bits(), end.theta.to_bits());
    }

    /// A mirror-symmetric path has zero net turn, so it can only solve
    /// equal-heading tasks — the tasks `SymmetryMode::Auto` activates on.
    #[test]
    fn mirror_symmetric_paths_keep_heading((n, p) in params(4), th in -PI..PI) {
        let half = mirror(&p, n);
        let sym: Vec<f64> = p.iter().zip(&half).map(|(a, b)| 0.5 * (a + b)).collect();
        let start = Pose::new(0.0, 0.0, th);
        let end = eval_path_end(&sym, n, &start, 200);
        prop_assert!(angle_diff(end.theta, th).abs() < 1e-9, "net turn {}", end.theta - th);

        let obj = PlanObjective {
            w_end_pos: 0.0, w_end_angle: 0.0, w_neg_length: 0.0, w_micro_arc: 0.0,
            w_total_length: 0.0, symmetry: SymmetryMode::On, w_symmetry: 1.0,
            ..PlanObjective::default()
        };
        let goal = Pose::new(end.x, end.y, end.theta);
        prop_assert!(obj.compute(&sym, n, &start, &goal) < 1e-20);
    }
}

#[cfg(feature = "path-traits")]
mod path_traits_props {
    use super::*;
    use clothoid::{ClothoidArc, ClothoidPath};
    use path_traits::{Path, Project, SegmentedPath};

    proptest! {
        #[test]
        fn project_recovers_points_on_the_arc(
            ks in -2.0..2.0f64, ke in -2.0..2.0f64, frac in 0.02..1.0f64, t in 0.0..=1.0f64,
        ) {
            // Arcs turning a full circle can pass within one grid step of
            // themselves; the coarse scan may then pick the other loop.
            // Keep the turn below 2π.
            let len = frac * 5.0f64.min(0.99 * 2.0 * PI / ks.abs().max(ke.abs()));
            let arc = ClothoidArc { start: Pose::new(0.0, 0.0, 0.0), ks, ke, length: len, n_steps: 128 };
            let p = arc.sample_at(t * len).unwrap();
            let s = arc.project(p).unwrap();
            prop_assert!((0.0..=len).contains(&s));
            let q = arc.sample_at(s).unwrap();
            let d = ((p.x - q.x).powi(2) + (p.y - q.y).powi(2)).sqrt();
            prop_assert!(d < 1e-3, "projection off by {d} (s0 = {}, s = {s})", t * len);
        }

        #[test]
        fn clothoid_path_end_matches_eval((n, p) in params(3), t in 0.0..=1.0f64) {
            let start = Pose::new(1.0, -2.0, 0.3);
            let path = ClothoidPath::from_params(&p, n, start, 32);
            let s = t * path.length();
            let (idx, local) = path.locate(s).unwrap();
            prop_assert!(idx < path.segment_count());
            prop_assert!(local >= 0.0);

            let end = path.sample_at(path.length()).unwrap();
            let want = eval_path_end(&p, n, &start, 32);
            prop_assert!((end.x - want.x).abs() < 1e-9 && (end.y - want.y).abs() < 1e-9);
        }
    }
}

#[cfg(feature = "collision")]
mod collision_props {
    use super::*;
    use clothoid::ClothoidArc;
    use clothoid::collision::polyzonotope::{Interval, IntervalBox};
    use clothoid::collision::{
        Intersection, Polytope, PoseUncertainty, SweptVolume, UncertainSweep,
    };
    use path_traits::Path;

    proptest! {
        /// Soundness: a point the footprint actually covers is never reported
        /// as `Disjoint`.
        #[test]
        fn swept_enclosure_covers_footprint(
            ks in -3.0..3.0f64, ke in -3.0..3.0f64, len in 0.1..6.0f64, th in -PI..PI,
            radius in 0.0..0.5f64, max_piece in 0.05..2.0f64,
            t in 0.0..=1.0f64, off_r in 0.0..0.999f64, off_a in -PI..PI,
        ) {
            let arc = ClothoidArc { start: Pose::new(0.5, -1.0, th), ks, ke, length: len, n_steps: 256 };
            let p = arc.sample_at(t * len).unwrap();
            let (qx, qy) = (p.x + off_r * radius * off_a.cos(), p.y + off_r * radius * off_a.sin());
            let eps = 1e-6;
            let point = Polytope::from_box(&IntervalBox(vec![
                Interval::new(qx - eps, qx + eps),
                Interval::new(qy - eps, qy + eps),
            ]));
            prop_assert_ne!(arc.intersection(&point, radius, max_piece, 4), Intersection::Disjoint);
        }

        /// Soundness with an uncertain start: the footprint of the path started
        /// at any allowed pose is never reported as `Disjoint`.
        #[test]
        fn uncertain_enclosure_covers_perturbed_paths(
            ks in -2.0..2.0f64, ke in -2.0..2.0f64, len in 0.1..5.0f64, th in -PI..PI,
            dx in 0.0..1.0f64, dy in 0.0..1.0f64, dth in 0.0..1.0f64,
            ax in -1.0..=1.0f64, ay in -1.0..=1.0f64, at in -1.0..=1.0f64,
            radius in 0.0..0.3f64, t in 0.0..=1.0f64, off_r in 0.0..0.999f64, off_a in -PI..PI,
        ) {
            let start = Pose::new(0.5, -1.0, th);
            let arc = ClothoidArc { start, ks, ke, length: len, n_steps: 256 };
            let moved = ClothoidArc {
                start: Pose::new(start.x + dx * ax, start.y + dy * ay, th + dth * at),
                ..arc
            };
            let p = moved.sample_at(t * len).unwrap();
            let (qx, qy) = (p.x + off_r * radius * off_a.cos(), p.y + off_r * radius * off_a.sin());
            let eps = 1e-6;
            let point = Polytope::from_box(&IntervalBox(vec![
                Interval::new(qx - eps, qx + eps),
                Interval::new(qy - eps, qy + eps),
            ]));
            let u = PoseUncertainty { dx, dy, dtheta: dth };
            prop_assert_ne!(arc.intersection_uncertain(&point, &u, radius, 0.5, 2), Intersection::Disjoint);
        }
    }
}
