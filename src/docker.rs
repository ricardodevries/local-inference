//! Model containers and the `docker` commands that query and control them.
//!
//! Each recipe names its container `vllm-<recipe>`. The launcher uses the
//! `vllm-` prefix to find model containers even after someone deletes a recipe.

use std::ffi::OsStr;
use std::os::unix::process::CommandExt;
use std::process::Command;

use anyhow::{Context, Result, bail};

/// Prefix of model container names and default Compose project names.
pub const PREFIX: &str = "vllm-";

/// External network that `docker/common.yaml` attaches the models to.
///
/// Compose does not create external networks. The `vllm-lan-firewall` unit
/// filters forwarded traffic by the network's bridge name, which comes from
/// `VLLM_BRIDGE` in `config.env`.
const NETWORK: &str = "vllm";

/// A model container as `docker ps --all` reports it.
#[derive(Debug)]
pub struct Container {
    /// Container name without the `vllm-` prefix, which is the recipe name.
    pub model: String,
    /// Docker state, such as `running`, `restarting` or `exited`.
    pub state: String,
    /// Status text, such as `Up 2 hours (healthy)`.
    pub status: String,
    /// Published ports. Empty unless the container runs.
    pub ports: String,
}

impl Container {
    /// Returns whether the container is running, paused or restarting.
    ///
    /// These are the containers that `docker ps` lists without `--all`.
    pub fn is_running(&self) -> bool {
        matches!(self.state.as_str(), "running" | "paused" | "restarting")
    }
}

/// Lists the model containers in every state.
///
/// # Errors
///
/// Returns an error if `docker ps` fails or prints a line in an unexpected format.
pub fn containers() -> Result<Vec<Container>> {
    let mut cmd = Command::new("docker");
    cmd.args(["ps", "--all", "--filter"])
        .arg(format!("name=^{PREFIX}"))
        .args([
            "--format",
            "{{.Names}}\t{{.State}}\t{{.Status}}\t{{.Ports}}",
        ]);
    run(&mut cmd)?.lines().map(parse).collect()
}

/// Parses a line of `docker ps` output in the format that [`containers`] requests.
fn parse(line: &str) -> Result<Container> {
    let fields: Vec<&str> = line.split('\t').collect();
    let [name, state, status, ports] = *fields else {
        bail!("unexpected docker ps output: {line:?}");
    };
    let model = name
        .strip_prefix(PREFIX)
        .with_context(|| format!("unexpected container name in docker ps output: {name:?}"))?;
    Ok(Container {
        model: model.to_owned(),
        state: state.to_owned(),
        status: status.to_owned(),
        ports: ports.to_owned(),
    })
}

/// Stops `containers` and waits until they exit.
///
/// # Errors
///
/// Returns an error if `docker stop` fails.
pub fn stop(containers: &[&Container]) -> Result<()> {
    let mut cmd = Command::new("docker");
    cmd.arg("stop").args(
        containers
            .iter()
            .map(|container| format!("{PREFIX}{}", container.model)),
    );
    run(&mut cmd)?;
    Ok(())
}

/// Creates the `vllm` network on a bridge called `bridge` unless the network exists.
///
/// # Errors
///
/// Returns an error if `docker network create` fails.
pub fn ensure_network(bridge: &str) -> Result<()> {
    if run(Command::new("docker").args(["network", "inspect", NETWORK])).is_ok() {
        return Ok(());
    }
    let mut cmd = Command::new("docker");
    cmd.args(["network", "create", "--opt"])
        .arg(format!("com.docker.network.bridge.name={bridge}"))
        .arg(NETWORK);
    run(&mut cmd)?;
    Ok(())
}

/// Replaces this process with `cmd`, which then gets the terminal, signals and exit status.
///
/// Returns only if `cmd` cannot start.
pub fn exec(cmd: &mut Command) -> anyhow::Error {
    let err = cmd.exec();
    anyhow::Error::new(err).context(format!("cannot run {}", describe(cmd)))
}

/// Runs `cmd` and returns its standard output.
///
/// # Errors
///
/// Returns an error with the command's standard error if it cannot start or fails.
fn run(cmd: &mut Command) -> Result<String> {
    let output = cmd
        .output()
        .with_context(|| format!("cannot run {}", describe(cmd)))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let reason = if stderr.trim().is_empty() {
            output.status.to_string()
        } else {
            stderr.trim().to_owned()
        };
        bail!("{} failed: {reason}", describe(cmd));
    }
    String::from_utf8(output.stdout)
        .with_context(|| format!("{} printed invalid UTF-8", describe(cmd)))
}

/// Formats `cmd` up to its first option, such as `docker network create`.
fn describe(cmd: &Command) -> String {
    let words: Vec<_> = std::iter::once(cmd.get_program())
        .chain(
            cmd.get_args()
                .take_while(|arg| !arg.as_encoded_bytes().starts_with(b"-")),
        )
        .map(OsStr::to_string_lossy)
        .collect();
    words.join(" ")
}
