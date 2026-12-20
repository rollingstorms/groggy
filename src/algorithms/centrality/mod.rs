mod betweenness;
mod closeness;
pub(crate) mod pagerank;

pub use betweenness::BetweennessCentrality;
pub use closeness::{ClosenessCentrality, ClosenessDirection};
pub use pagerank::{PageRank, PageRankResult};

use crate::algorithms::registry::Registry;

pub fn register_algorithms(registry: &Registry) -> anyhow::Result<()> {
    pagerank::register(registry)?;
    betweenness::register(registry)?;
    closeness::register(registry)?;
    Ok(())
}
