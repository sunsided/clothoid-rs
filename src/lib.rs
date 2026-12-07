//! # clothoid
//!
//! A Rust library for computing and fitting **Clothoids** (also known as
//! **Euler spirals** or **Cornu spirals**). A clothoid is a curve whose
//! curvature changes linearly with its arc length.
//!
//! ## Usage
//!
//! ```
//! use clothoid::Clothoid;
//!
//! let clothoid = Clothoid::new(1.0);
//! let angle = clothoid.direction_angle(0.5);
//! ```
//!
//! ## Choosing an Optimizer
//!
//! The `FitState` supports two derivative-free optimizers for path fitting:
//!
//! - **Nelder-Mead** (default) — The original simplex method. Fast per-iteration
//!   (500 evaluations per step), good for simple paths. Created with `FitState::new()`.
//!   Requires the `nelder-mead` feature (enabled by default).
//! - **CMA-ES** — Covariance Matrix Adaptation Evolution Strategy. More robust on
//!   difficult, non-convex landscapes but evaluates more candidates per generation.
//!   Created with `FitState::cma_es()`.
//!
//! Both share the same `FitState` API. Press `O` in the interactive demo to toggle
//! between them.
//!
//! ## Path Traits
//!
//! When the `path-traits` feature is enabled (default), the crate provides
//! [`ClothoidArc`], [`LinearSegment`], [`ClothoidPath`], and [`Vec2`] implementing
//! the [`path_traits`](https://crates.io/crates/path-traits) hierarchy. This allows
//! downstream crates to treat clothoid paths generically via traits such as
//! `Path`, `SegmentedPath`, `Tangent`, `Heading`, `Curved`, `FrenetFrame`, and
//! `Project`.
//!
#![cfg_attr(feature = "path-traits", doc = "```")]
#![cfg_attr(feature = "path-traits", doc = "use clothoid::ClothoidArc;")]
#![cfg_attr(feature = "path-traits", doc = "use clothoid::optimizer::Pose;")]
#![cfg_attr(
    feature = "path-traits",
    doc = "use path_traits::{Path, Heading, Curved};"
)]
#![cfg_attr(feature = "path-traits", doc = "")]
#![cfg_attr(feature = "path-traits", doc = "let arc = ClothoidArc {")]
#![cfg_attr(feature = "path-traits", doc = "    start: Pose::new(0.0, 0.0, 0.0),")]
#![cfg_attr(feature = "path-traits", doc = "    ks: 0.0,")]
#![cfg_attr(feature = "path-traits", doc = "    ke: 1.0,")]
#![cfg_attr(feature = "path-traits", doc = "    length: 5.0,")]
#![cfg_attr(feature = "path-traits", doc = "    n_steps: 256,")]
#![cfg_attr(feature = "path-traits", doc = "};")]
#![cfg_attr(feature = "path-traits", doc = "")]
#![cfg_attr(feature = "path-traits", doc = "let pt = arc.sample_at(2.5).unwrap();")]
#![cfg_attr(
    feature = "path-traits",
    doc = "let heading = arc.heading_at(2.5).unwrap();"
)]
#![cfg_attr(
    feature = "path-traits",
    doc = "let curvature = arc.curvature_at(2.5).unwrap();"
)]
#![cfg_attr(feature = "path-traits", doc = "```")]
//!
//! Use [`Clothoid::into_arc`] to convert a `Clothoid` into a bounded arc:
//!
#![cfg_attr(feature = "path-traits", doc = "```")]
#![cfg_attr(feature = "path-traits", doc = "use clothoid::Clothoid;")]
#![cfg_attr(feature = "path-traits", doc = "use path_traits::Path;")]
#![cfg_attr(feature = "path-traits", doc = "")]
#![cfg_attr(feature = "path-traits", doc = "let c = Clothoid::new(2.0);")]
#![cfg_attr(feature = "path-traits", doc = "let arc = c.into_arc(4.0);")]
#![cfg_attr(
    feature = "path-traits",
    doc = "assert!((arc.length() - 4.0).abs() < 1e-10);"
)]
#![cfg_attr(feature = "path-traits", doc = "```")]
//!
//! ## Features
//!
//! - `path-traits` (default) — enables `path_traits` integration with
//!   [`ClothoidArc`], [`LinearSegment`], [`ClothoidPath`], and [`Vec2`].
//! - `collision` — swept-footprint collision checks against convex obstacles
//!   using zonotopes from the `polyzonotope` crate, also with an uncertain
//!   start pose. Needs Rust 1.89.

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod fit;
pub mod optimizer;

pub use fit::{DefaultPlanner, Planner};
pub use optimizer::{PlanObjective, SymmetryMode};

pub use optimizer::CmaEs;
pub use optimizer::NelderMead;
pub use optimizer::Optimizer;

#[cfg(feature = "path-traits")]
#[cfg_attr(docsrs, doc(cfg(feature = "path-traits")))]
pub mod path_traits_impls;
#[cfg(feature = "path-traits")]
#[cfg_attr(docsrs, doc(cfg(feature = "path-traits")))]
pub use path_traits_impls::{ArcSegment, ClothoidArc, ClothoidPath, LinearSegment, Vec2};

#[cfg(feature = "collision")]
#[cfg_attr(docsrs, doc(cfg(feature = "collision")))]
pub mod collision;

/// A point in 2D Cartesian space.
///
/// Stores `x` and `y` coordinates as 64-bit floating-point values.
#[derive(Debug, Default, Copy, Clone, PartialOrd, PartialEq)]
pub struct Point2 {
    /// The x-coordinate.
    pub x: f64,
    /// The y-coordinate.
    pub y: f64,
}

/// A Clothoid (Euler spiral) curve.
///
/// A clothoid is a curve whose curvature changes linearly with its arc length.
/// Use [`Clothoid::into_arc`] to sample points, headings and curvature.
///
/// The scaling factor `a` determines the "tightness" of the spiral: larger
/// values produce gentler curves.
pub struct Clothoid {
    /// The scaling factor of the clothoid.
    ///
    /// Controls the rate at which curvature changes with arc length.
    a: f64,
}

impl Clothoid {
    /// Creates a new [`Clothoid`] with the given scaling factor `a`.
    ///
    /// # Arguments
    ///
    /// * `a` — The scaling factor. Larger values produce gentler curves.
    #[must_use]
    pub fn new(a: f64) -> Self {
        Self { a }
    }

    /// Computes the direction angle at a given arc length along the clothoid.
    ///
    /// The direction angle is given by `θ(s) = s² / (2a²)`, where `s` is the
    /// arc length and `a` is the scaling factor.
    ///
    /// # Arguments
    ///
    /// * `arc_length` — The arc length `s` along the clothoid.
    ///
    /// # Returns
    ///
    /// The direction angle in radians.
    #[inline]
    #[must_use]
    pub fn direction_angle(&self, arc_length: f64) -> f64 {
        0.5 * (arc_length * arc_length) / (self.a * self.a)
    }

    /// Converts this `Clothoid` into a bounded [`ClothoidArc`] of the given length.
    ///
    /// The arc starts at the origin `(0, 0, 0)` with `ks = 0.0` and
    /// `ke = length / (a * a)`, matching the crate's convention that
    /// `direction_angle(s) = s² / (2a²)` so that `κ(s) = dθ/ds = s / a²`.
    ///
    /// # Arguments
    ///
    /// * `length` — The arc-length of the resulting bounded segment.
    ///
    /// # Returns
    ///
    /// A [`ClothoidArc`] implementing `path_traits::Path`.
    ///
    /// This method requires the `path-traits` feature.
    #[cfg(feature = "path-traits")]
    #[cfg_attr(docsrs, doc(cfg(feature = "path-traits")))]
    #[must_use]
    pub fn into_arc(self, length: f64) -> ClothoidArc {
        ClothoidArc {
            start: crate::optimizer::Pose::new(0.0, 0.0, 0.0),
            ks: 0.0,
            ke: length / (self.a * self.a),
            length,
            n_steps: 256,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn it_works() {
        let clothoid = Clothoid::new(1.);
        let alpha = clothoid.direction_angle(0.);
        assert_eq!(alpha, 0.);
    }
}
