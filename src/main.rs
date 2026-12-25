//! Command-line interface for the model recipes in this repository.
//!
//! Every recipe publishes the API on the same address, so `up` and `start`
//! stop the other model containers first.

mod docker;
mod project;
mod recipe;
mod ui;

use std::process::ExitCode;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use console::style;

use crate::docker::Container;
use crate::project::{Env, Project};
use crate::recipe::{Recipe, Runtime};

#[derive(Debug, Parser)]
#[command(
    version,
    about,
    arg_required_else_help = true,
    help_template = "{name} {version}\n{about}\n\n{usage-heading} {usage}\n\n{all-args}"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List models, checkpoint revisions and container status
    List,
    /// Show running model containers
    Ps,
    #[command(flatten)]
    Model(ModelCommand),
    /// Print the models that COMMAND accepts as `name:description` lines for shell completion
    #[command(name = "__complete", hide = true)]
    Complete { command: String },
}

#[derive(Debug, Subcommand)]
enum ModelCommand {
    /// Create or update a model's container and start it
    Up(ModelArg),
    /// Stop a model and keep its container and compile cache
    Stop(ModelArg),
    /// Start a model's existing container
    Start(ModelArg),
    /// Remove a model's container
    Down {
        /// Also delete the model's compile cache
        #[arg(short, long)]
        volumes: bool,
        /// Skip the compile cache deletion prompt
        #[arg(short, long)]
        yes: bool,
        #[command(flatten)]
        model: ModelArg,
    },
    /// Show a model's logs
    Logs {
        /// Show only the last LINES lines
        #[arg(short = 'n', long, value_name = "LINES")]
        tail: Option<u32>,
        /// Print logs and exit
        #[arg(long)]
        no_follow: bool,
        #[command(flatten)]
        model: ModelArg,
    },
    /// Download a model's weights into its runtime cache
    Download {
        /// Download every recipe in name order
        #[arg(long, conflicts_with = "model")]
        all: bool,
        #[command(flatten)]
        model: ModelArg,
    },
    /// Print a model's merged Compose configuration, including secrets
    Config {
        /// Validate the configuration without printing it
        #[arg(long)]
        check: bool,
        #[command(flatten)]
        model: ModelArg,
    },
}

#[derive(Debug, Args)]
struct ModelArg {
    /// Recipe name from recipes/ (omit to choose from a terminal menu)
    model: Option<String>,
}

/// The models that a command offers in its menu and in shell completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    /// Every recipe.
    All,
    /// Recipes with a container in any state.
    Existing,
    /// Recipes with a running, paused or restarting container.
    Running,
}

impl ModelCommand {
    fn model(&self) -> Option<&str> {
        let (Self::Up(arg)
        | Self::Stop(arg)
        | Self::Start(arg)
        | Self::Down { model: arg, .. }
        | Self::Logs { model: arg, .. }
        | Self::Download { model: arg, .. }
        | Self::Config { model: arg, .. }) = self;
        arg.model.as_deref()
    }

    fn scope(&self) -> Scope {
        match self {
            Self::Up(_) | Self::Download { .. } | Self::Config { .. } => Scope::All,
            Self::Stop(_) | Self::Start(_) | Self::Down { .. } => Scope::Existing,
            Self::Logs { .. } => Scope::Running,
        }
    }

    fn prompt(&self) -> &'static str {
        match self {
            Self::Up(_) => "Start which model?",
            Self::Stop(_) => "Stop which model?",
            Self::Start(_) => "Resume which model?",
            Self::Down { .. } => "Remove which model's container?",
            Self::Logs { .. } => "Show logs for which model?",
            Self::Download { .. } => "Download which model?",
            Self::Config { .. } => "Print the configuration of which model?",
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{} {err:#}", style("error:").red().bold().for_stderr());
            ExitCode::FAILURE
        }
    }
}

fn run(command: Command) -> Result<()> {
    match command {
        Command::List => list(&Project::locate()?),
        Command::Ps => ps(),
        Command::Model(command) => model(&Project::locate()?, &command),
        Command::Complete { command } => complete(&Project::locate()?, &command),
    }
}

fn list(project: &Project) -> Result<()> {
    let containers = docker::containers()?;
    let rows: Vec<[String; 4]> = project
        .recipes
        .iter()
        .map(|recipe| {
            let status = containers
                .iter()
                .find(|container| container.model == recipe.name)
                .map_or_else(|| style("no container").dim().to_string(), status);
            [
                recipe.name.clone(),
                recipe.model.clone(),
                recipe.revision().to_owned(),
                status,
            ]
        })
        .collect();
    ui::table(["MODEL", "HUGGING FACE ID", "REVISION", "STATUS"], &rows);
    warn_invalid(project);
    Ok(())
}

/// Prints a warning for each recipe that cannot be read or parsed.
fn warn_invalid(project: &Project) {
    for invalid in &project.invalid {
        eprintln!(
            "{} {:#}",
            style("warning:").yellow().bold().for_stderr(),
            invalid.error
        );
    }
}

fn ps() -> Result<()> {
    let rows: Vec<[String; 3]> = docker::containers()?
        .iter()
        .filter(|container| container.is_running())
        .map(|container| {
            [
                container.model.clone(),
                status(container),
                container.ports.clone(),
            ]
        })
        .collect();
    if rows.is_empty() {
        eprintln!("No model is running.");
    } else {
        ui::table(["MODEL", "STATUS", "PORTS"], &rows);
    }
    Ok(())
}

/// Colors a container's status: green when it serves, yellow while it starts or is paused, red when it fails.
fn status(container: &Container) -> String {
    let text = style(&container.status);
    let text = match container.state.as_str() {
        "running" if container.status.contains("(unhealthy)") => text.red(),
        "running" if container.status.contains("(health: starting)") => text.yellow(),
        "running" => text.green(),
        "paused" => text.yellow(),
        "restarting" | "dead" => text.red(),
        _ => text.dim(),
    };
    text.to_string()
}

fn model(project: &Project, command: &ModelCommand) -> Result<()> {
    let env = project.env()?;
    if matches!(command, ModelCommand::Download { all: true, .. }) {
        return download_all(project, &env);
    }
    let recipe = choose(project, command)?;
    if let ModelCommand::Download { .. } = command {
        return Err(docker::exec(&mut download(project, &env, recipe)));
    }
    if recipe.runtime() == Runtime::Flare
        && matches!(command, ModelCommand::Up(_) | ModelCommand::Config { .. })
    {
        ensure!(
            env.get("VLLM_API_KEY")
                .is_some_and(|key| !key.trim().is_empty()),
            "Flare requires a nonempty VLLM_API_KEY in .env"
        );
    }
    let mut compose = project.compose(&env, recipe)?;
    match command {
        ModelCommand::Up(_) => {
            let bridge = env
                .get("VLLM_BRIDGE")
                .context("config.env does not set VLLM_BRIDGE")?;
            docker::ensure_network(bridge)?;
            check_flare(project, &env, recipe)?;
            stop_others(&docker::containers()?, recipe)?;
            compose.args(["up", "--detach"]);
            if recipe.runtime() == Runtime::Flare {
                // Compose does not detect changes in an environment-backed secret.
                compose.arg("--force-recreate");
            }
        }
        ModelCommand::Stop(_) => {
            compose.arg("stop");
        }
        ModelCommand::Start(_) => {
            let containers = docker::containers()?;
            if !has_container(&containers, recipe) {
                bail!("{0} has no container; create it with `up {0}`", recipe.name);
            }
            check_flare(project, &env, recipe)?;
            stop_others(&containers, recipe)?;
            compose.arg("start");
        }
        ModelCommand::Down { volumes, yes, .. } => {
            if *volumes
                && recipe.runtime() == Runtime::Vllm
                && !*yes
                && ui::interactive()
                && !ui::confirm(&format!("Delete the compile cache of {}?", recipe.name))?
            {
                bail!("cancelled");
            }
            compose.arg("down");
            if *volumes {
                compose.arg("--volumes");
            }
        }
        ModelCommand::Logs {
            tail, no_follow, ..
        } => {
            if !has_container(&docker::containers()?, recipe) {
                bail!("{} has no container", recipe.name);
            }
            compose.arg("logs");
            if !no_follow {
                compose.arg("--follow");
            }
            if let Some(lines) = tail {
                compose.arg("--tail").arg(lines.to_string());
            }
        }
        ModelCommand::Download { .. } => {
            unreachable!("handled before building the Compose command")
        }
        ModelCommand::Config { check, .. } => {
            compose.arg("config");
            if *check {
                compose.arg("--quiet");
            }
        }
    }
    Err(docker::exec(&mut compose))
}

/// Check the host and the offline cache before stopping a working server.
fn check_flare(project: &Project, env: &Env, recipe: &Recipe) -> Result<()> {
    let Some(core) = recipe.flare_core() else {
        return Ok(());
    };
    let check = |args: &[&str]| -> Result<bool> {
        Ok(project
            .compose(env, recipe)?
            .args(["run", "--rm", "-T", "--no-deps", "vllm"])
            .args(args)
            .status()
            .context("cannot check Flare readiness")?
            .success())
    };
    ensure!(
        check(&["doctor"])?,
        "Flare host check failed for {}",
        recipe.name
    );
    let mut verify = vec!["download", "--offline"];
    verify.extend(core.iter().map(String::as_str));
    ensure!(
        check(&verify)?,
        "Flare cache check failed. Run `local-inference download {}`",
        recipe.name
    );
    Ok(())
}

/// Builds the downloader for one recipe using its serving revision.
fn download(project: &Project, env: &Env, recipe: &Recipe) -> std::process::Command {
    let mut cmd = project.docker_compose(env);
    if let Some(core) = recipe.flare_core() {
        cmd.args([
            "-f",
            "docker/flare-download.yaml",
            "run",
            "--build",
            "--rm",
            "flare",
            "download",
        ])
        .args(core);
    } else {
        cmd.args(["-f", "docker/download.yaml", "run", "--rm", "download"])
            .env("MODEL", &recipe.model)
            .env("REVISION", recipe.revision());
    }
    cmd
}

fn download_all(project: &Project, env: &Env) -> Result<()> {
    warn_invalid(project);
    if project.recipes.is_empty() {
        bail!("no recipes in recipes/");
    }
    for recipe in &project.recipes {
        let mut cmd = download(project, env, recipe);
        eprintln!("Downloading {} at {}", recipe.name, recipe.revision());
        let status = cmd
            .status()
            .with_context(|| format!("cannot start download for {}", recipe.name))?;
        if !status.success() {
            bail!("download failed for {} ({status})", recipe.name);
        }
    }
    Ok(())
}

/// Returns the recipe that `command` names, or asks the user to choose one.
fn choose<'a>(project: &'a Project, command: &ModelCommand) -> Result<&'a Recipe> {
    if let Some(name) = command.model() {
        return project.recipe(name);
    }
    warn_invalid(project);
    let candidates = candidates(project, command.scope())?;
    if candidates.is_empty() {
        bail!(match command.scope() {
            Scope::All => "no recipes in recipes/",
            Scope::Existing => "no model has a container",
            Scope::Running => "no model is running",
        });
    }
    if !ui::interactive() {
        let names: Vec<&str> = candidates
            .iter()
            .map(|(recipe, _)| recipe.name.as_str())
            .collect();
        bail!("missing model; expected one of: {}", names.join(", "));
    }
    let items: Vec<(&str, &str)> = candidates
        .iter()
        .map(|(recipe, description)| (recipe.name.as_str(), description.as_str()))
        .collect();
    let index = ui::select(command.prompt(), &items)?;
    Ok(candidates[index].0)
}

/// Returns the recipes in `scope`, each with its Hugging Face ID or container status.
fn candidates(project: &Project, scope: Scope) -> Result<Vec<(&Recipe, String)>> {
    if scope == Scope::All {
        return Ok(project
            .recipes
            .iter()
            .map(|recipe| (recipe, recipe.model.clone()))
            .collect());
    }
    let containers = docker::containers()?;
    Ok(project
        .recipes
        .iter()
        .filter_map(|recipe| {
            let container = containers
                .iter()
                .find(|container| container.model == recipe.name)?;
            (scope == Scope::Existing || container.is_running())
                .then(|| (recipe, container.status.clone()))
        })
        .collect())
}

fn has_container(containers: &[Container], recipe: &Recipe) -> bool {
    containers
        .iter()
        .any(|container| container.model == recipe.name)
}

/// Stops the running model containers other than `recipe`'s, including containers without a recipe.
fn stop_others(containers: &[Container], recipe: &Recipe) -> Result<()> {
    let others: Vec<&Container> = containers
        .iter()
        .filter(|container| container.is_running() && container.model != recipe.name)
        .collect();
    if others.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = others
        .iter()
        .map(|container| container.model.as_str())
        .collect();
    eprintln!("Stopping {}", names.join(", "));
    docker::stop(&others)
}

/// Prints the completion candidates for `command`, or nothing if it takes no model.
fn complete(project: &Project, command: &str) -> Result<()> {
    let Ok(Cli {
        command: Command::Model(command),
    }) = Cli::try_parse_from([env!("CARGO_BIN_NAME"), command])
    else {
        return Ok(());
    };
    for (recipe, description) in candidates(project, command.scope())? {
        println!("{}:{description}", recipe.name.replace(':', r"\:"));
    }
    Ok(())
}
