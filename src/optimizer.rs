//! Path evaluation and optimization utilities for clothoid fitting.
//!
//! This module provides:
//! - RK4 integration for clothoid arcs with linearly varying curvature
//! - Path evaluation from flat parameter vectors
//! - Nelder-Mead and CMA-ES optimizers for derivative-free minimization
//! - A linear congruential generator (LCG) for reproducible random initialization

pub mod angle;
pub mod integrate;
pub mod objective;
pub mod path;
pub mod pose;
pub mod state;

pub use angle::angle_diff;
pub use integrate::{integrate_clothoid, integrate_clothoid_end, rk4_step};
pub use objective::{PlanObjective, SymmetryMode, compute_end_errors, is_symmetric_task};
pub use path::{PathSegment, SegmentKind, eval_path, eval_path_end, eval_path_segmented};
pub use pose::Pose;
pub use state::ClothoidState;

pub mod solver;
pub use solver::Optimizer;

pub mod nelder_mead;
pub use nelder_mead::NelderMead;

pub mod cmaes;
pub mod linalg;
pub mod rng;

pub use cmaes::CmaEs;
pub use linalg::jacobi_eigen;
pub use rng::randn;
pub use rng::{DEFAULT_RNG_SEED, Lcg};
