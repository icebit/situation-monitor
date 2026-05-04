use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub term: String,
    pub stem: String,
    pub changepoint_year: u32,
    pub pre_mean: f64,
    pub post_mean: f64,
    pub log2_fold_change: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub significant: bool,
}
