//! Recipes describe how to serve one model with vLLM or Flare.
//!
//! `docker/defaults.toml` and every `recipes/<name>.toml` use the same format:
//!
//! - `runtime`: `vllm` (default) or `flare`. Only vLLM inherits `docker/defaults.toml`.
//! - `model`: Hugging Face repository. Required after the merge.
//! - `revision`: checkpoint revision, by default `main`.
//! - `gpus`: number of GPUs to reserve, or `"all"` for vLLM.
//! - `chat-template`: Jinja file to mount and pass to `--chat-template`.
//!   Relative paths start at the checkout.
//! - `[args]`: server flags without the leading `--`. A string or number becomes
//!   `--key value`, `true` becomes `--key`, `false` becomes `--no-key`, an array
//!   becomes `--key v1 v2` and a table becomes `--key '<JSON>'`.
//! - `[env]`: container environment variables with string, number or boolean values.
//! - `[service]`: other keys of the Compose service, such as `ipc` or `healthcheck`.
//!
//! A recipe's values replace the defaults with the same key. `[args]`, `[env]`
//! and `[service]` merge key by key. [`Recipe::compose`] turns the result into
//! a Compose file that the launcher merges over common and runtime settings. Compose
//! interpolates `${VAR}` in every string of that file.

use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Map, Value as Json, json};
use toml::{Table, Value};

use crate::docker;

/// Path of the chat template inside the container.
///
/// Any path works if the read-only mount and `--chat-template` agree. It stays
/// outside the Hugging Face cache and the compile cache volume.
const CHAT_TEMPLATE: &str = "/opt/vllm/chat_template.jinja";

/// Flags that come from top-level keys instead of `[args]`.
///
/// `model` is the positional argument of `vllm serve` and `revision` must match
/// the checkpoint that `download` fetches, so `[args]` must not set them.
const RESERVED_ARGS: [&str; 2] = ["model", "revision"];

/// Service keys that the launcher generates.
///
/// `container_name` must be `vllm-<name>` for `docker.rs` to find the container.
/// `entrypoint` comes from the runtime image or its Compose file. Compose
/// would replace, not merge, `command` from `[service]`. The other keys have
/// dedicated recipe keys.
const RESERVED_SERVICE: [&str; 5] = [
    "container_name",
    "command",
    "entrypoint",
    "environment",
    "deploy",
];

/// The runtime selects the downloader, serving image and command line.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Runtime {
    #[default]
    Vllm,
    Flare,
}

/// The contents of `docker/defaults.toml` or of one recipe file.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct Settings {
    #[serde(default)]
    runtime: Runtime,
    model: Option<String>,
    revision: Option<String>,
    gpus: Option<Gpus>,
    chat_template: Option<PathBuf>,
    #[serde(default)]
    args: Table,
    #[serde(default)]
    env: Table,
    #[serde(default)]
    service: Table,
}

impl Settings {
    /// Reads and parses the TOML file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, is not valid TOML, has an
    /// unknown key or has a value of the wrong type.
    pub fn read(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("invalid {}", path.display()))
    }

    /// Returns `self` with the values of `other` applied on top.
    ///
    /// `[args]`, `[env]` and `[service]` merge key by key. A replaced key keeps
    /// its position, so default vLLM flags stay first on the command line.
    fn merge(mut self, other: Self) -> Self {
        self.args.extend(other.args);
        self.env.extend(other.env);
        self.service.extend(other.service);
        Self {
            runtime: other.runtime,
            model: other.model.or(self.model),
            revision: other.revision.or(self.revision),
            gpus: other.gpus.or(self.gpus),
            chat_template: other.chat_template.or(self.chat_template),
            ..self
        }
    }
}

/// GPUs that the container reserves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Value")]
enum Gpus {
    All,
    Count(NonZeroU32),
}

impl TryFrom<Value> for Gpus {
    type Error = String;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        match value {
            Value::String(text) if text == "all" => Ok(Self::All),
            Value::Integer(count) => u32::try_from(count)
                .ok()
                .and_then(NonZeroU32::new)
                .map(Self::Count)
                .ok_or_else(|| format!("expected a positive GPU count, found {count}")),
            _ => Err(format!(
                "expected a positive integer or \"all\", found {value}"
            )),
        }
    }
}

/// A model that the launcher can serve: one `recipes/<name>.toml` merged over the defaults.
#[derive(Debug)]
pub struct Recipe {
    /// File name without `.toml`, which the CLI uses as the model name.
    pub name: String,
    /// Hugging Face repository.
    pub model: String,
    settings: Settings,
}

impl Recipe {
    /// Applies vLLM defaults only to vLLM recipes.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing model or incompatible runtime settings.
    pub fn new(name: String, defaults: &Settings, recipe: Settings) -> Result<Self> {
        let settings = match recipe.runtime {
            Runtime::Vllm => defaults.clone().merge(recipe),
            Runtime::Flare => {
                ensure!(
                    recipe.chat_template.is_none(),
                    "Flare cores include their own chat template"
                );
                ensure!(
                    matches!(recipe.gpus, Some(Gpus::Count(_))),
                    "Flare requires a GPU count"
                );
                for flag in [
                    "gpus",
                    "tensor-parallel",
                    "filename",
                    "offline",
                    "publisher-keys",
                    "api-key-file",
                ] {
                    ensure!(
                        !recipe.args.contains_key(flag),
                        "args.{flag}: the launcher sets this flag"
                    );
                }
                recipe
            }
        };
        let model = settings.model.clone().context("missing the `model` key")?;
        Ok(Self {
            name,
            model,
            settings,
        })
    }

    /// Returns the server and downloader to use for this recipe.
    pub fn runtime(&self) -> Runtime {
        self.settings.runtime
    }

    /// Flare uses the same repository, primary file and GPU count for download and offline lookup.
    pub fn flare_core(&self) -> Option<Vec<String>> {
        let (Runtime::Flare, Some(Gpus::Count(count))) = (self.runtime(), self.settings.gpus)
        else {
            return None;
        };
        let ranks = (0..count.get())
            .map(|rank| rank.to_string())
            .collect::<Vec<_>>()
            .join(",");
        Some(
            [
                &self.model,
                "--revision",
                self.revision(),
                "--filename",
                "model.safetensors",
                "--publisher-keys",
                "/opt/flare/publisher.json",
                "--gpus",
                &ranks,
            ]
            .map(str::to_owned)
            .into(),
        )
    }

    /// Returns the checkpoint revision, defaulting to the repository's main branch.
    pub fn revision(&self) -> &str {
        self.settings.revision.as_deref().unwrap_or("main")
    }

    /// Returns the Compose project name: `vllm-<name>` with dots replaced by dashes.
    ///
    /// Compose project names must not contain dots. The compile cache volume and
    /// the container belong to this project, so renaming a recipe orphans both.
    fn project(&self) -> String {
        format!("{}{}", docker::PREFIX, self.name.replace('.', "-"))
    }

    /// Returns the Compose file for this recipe.
    ///
    /// `root` is the checkout, which relative chat template paths start from.
    ///
    /// # Errors
    ///
    /// Returns an error if a key or value cannot become part of the server
    /// command line or the Compose service, or if the chat template is missing.
    pub fn compose(&self, root: &Path) -> Result<Json> {
        let settings = &self.settings;
        let mut command = if let Some(core) = self.flare_core() {
            let mut args = vec!["run".to_owned()];
            args.extend(core);
            args.extend(["--offline", "--api-key-file", "/run/secrets/api_key"].map(str::to_owned));
            args
        } else {
            vec![
                self.model.clone(),
                "--revision".to_owned(),
                self.revision().to_owned(),
            ]
        };
        command.extend(server_args(&settings.args)?);

        let mut service = Map::new();
        for (key, value) in &settings.service {
            ensure!(
                !RESERVED_SERVICE.contains(&key.as_str()),
                "service.{key}: the launcher sets this key"
            );
            service.insert(
                key.clone(),
                json(value).with_context(|| format!("service.{key}"))?,
            );
        }

        if let Some(template) = &settings.chat_template {
            ensure!(
                !settings.args.contains_key("chat-template"),
                "set `chat-template` at the top level or in [args], not in both"
            );
            ensure!(
                root.join(template).is_file(),
                "chat-template: {} is not a file",
                template.display()
            );
            // Compose reads a short volume source without `./` or `/` as a named volume.
            let source = template
                .to_str()
                .filter(|path| !path.contains(':'))
                .context("chat-template: the path must be UTF-8 and must not contain ':'")?;
            let source = if template.is_absolute() {
                source.to_owned()
            } else {
                format!("./{}", source.trim_start_matches("./"))
            };
            service
                .entry("volumes")
                .or_insert_with(|| Json::Array(Vec::new()))
                .as_array_mut()
                .context("service.volumes: expected an array")?
                .push(format!("{source}:{CHAT_TEMPLATE}:ro").into());
            command.extend(["--chat-template".to_owned(), CHAT_TEMPLATE.to_owned()]);
        }

        let mut environment = Map::new();
        for (key, value) in &settings.env {
            let value = scalar(value).with_context(|| format!("env.{key}"))?;
            environment.insert(key.clone(), value.into());
        }

        let gpus = match settings.gpus.context("missing the `gpus` key")? {
            Gpus::All => json!("all"),
            Gpus::Count(count) => json!(count),
        };
        service.insert(
            "container_name".to_owned(),
            format!("{}{}", docker::PREFIX, self.name).into(),
        );
        service.insert("command".to_owned(), command.into());
        service.insert("environment".to_owned(), environment.into());
        // `compute` and `utility` let the runtime use CUDA and query the GPUs with NVML.
        service.insert(
            "deploy".to_owned(),
            json!({
                "resources": {
                    "reservations": {
                        "devices": [{
                            "driver": "nvidia",
                            "count": gpus,
                            "capabilities": ["compute", "utility"],
                        }],
                    },
                },
            }),
        );

        Ok(json!({
            "name": self.project(),
            "services": { "vllm": service },
        }))
    }
}

/// Converts `[args]` to server command-line arguments.
fn server_args(args: &Table) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for (key, value) in args {
        ensure!(
            !key.is_empty() && !key.starts_with('-'),
            "args.{key}: write the flag name without leading dashes"
        );
        ensure!(
            !RESERVED_ARGS.contains(&key.as_str()),
            "args.{key}: set the top-level `{key}` key instead"
        );
        let flag = format!("--{key}");
        match value {
            Value::Boolean(true) => out.push(flag),
            Value::Boolean(false) => out.push(format!("--no-{key}")),
            Value::Array(items) => {
                ensure!(!items.is_empty(), "args.{key}: the array is empty");
                out.push(flag);
                for item in items {
                    out.push(scalar(item).with_context(|| format!("args.{key}"))?);
                }
            }
            Value::Table(_) => {
                out.push(flag);
                out.push(
                    json(value)
                        .with_context(|| format!("args.{key}"))?
                        .to_string(),
                );
            }
            _ => {
                out.push(flag);
                out.push(scalar(value).with_context(|| format!("args.{key}"))?);
            }
        }
    }
    Ok(out)
}

/// Returns a string, number or boolean as text.
fn scalar(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Integer(number) => Ok(number.to_string()),
        Value::Float(number) => Ok(number.to_string()),
        Value::Boolean(flag) => Ok(flag.to_string()),
        _ => bail!(
            "expected a string, number or boolean, found {}",
            value.type_str()
        ),
    }
}

/// Converts a TOML value to JSON.
fn json(value: &Value) -> Result<Json> {
    Ok(match value {
        Value::String(text) => text.as_str().into(),
        Value::Integer(number) => (*number).into(),
        Value::Float(number) => serde_json::Number::from_f64(*number)
            .map(Json::Number)
            .with_context(|| format!("{number} has no JSON representation"))?,
        Value::Boolean(flag) => (*flag).into(),
        Value::Datetime(_) => bail!("dates are not supported"),
        Value::Array(items) => items.iter().map(json).collect::<Result<_>>()?,
        Value::Table(table) => table
            .iter()
            .map(|(key, value)| Ok((key.clone(), json(value)?)))
            .collect::<Result<Map<_, _>>>()?
            .into(),
    })
}
