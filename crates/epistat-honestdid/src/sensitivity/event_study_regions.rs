#[path = "event_study_directional_region.rs"]
mod directional_region;
#[path = "event_study_joint_path.rs"]
mod joint_path;
#[path = "event_study_optimization_surface.rs"]
mod optimization_surface;

pub(crate) use directional_region::{
    assess_honest_event_study_directional_region_with_config, calibrate_directional_region,
};
#[cfg(test)]
pub(crate) use joint_path::assess_honest_event_study_joint_path_region;
pub(crate) use joint_path::assess_honest_event_study_joint_path_region_with_config;
pub(crate) use optimization_surface::{
    assess_honest_event_study_optimization_surface_region_adaptive_with_config,
    assess_honest_event_study_optimization_surface_region_with_config,
};
