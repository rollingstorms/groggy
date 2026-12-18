//! Varied retained archive workflows; one fixture per process.
#[path = "support/retained_archive.rs"]
mod workflow;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "{}",
        serde_json::to_string_pretty(&workflow::run(workflow::Config::args()?, |_| {})?)?
    );
    Ok(())
}
