//! The repository checkout: recipes, environment files and Compose commands.
//!
//! The launcher lives at `bin/local-inference`. [`Project::locate`] searches
//! its parent directories for `docker/common.yaml`.
//! Each `recipes/<name>.toml` is a [`Recipe`]. [`Project::compose`] passes its
//! Compose file to `docker compose` on standard input and merges it over
//! `docker/common.yaml` and the runtime's Compose file, so the launcher writes no files.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use crate::recipe::{Recipe, Runtime, Settings};

/// Compose file that every recipe extends, relative to the checkout.
const COMMON_FILE: &str = "docker/common.yaml";

/// Settings that vLLM recipes extend, relative to the checkout.
const DEFAULTS_FILE: &str = "docker/defaults.toml";

/// Directory of the recipes, relative to the checkout.
const RECIPES_DIR: &str = "recipes";

/// Largest recipe Compose file, in bytes, that [`Project::compose`] accepts.
///
/// The launcher writes the whole file into a pipe and then replaces itself with
/// `docker compose`, so nothing reads the pipe during the write. A Linux pipe
/// buffers 64 KiB by default. A larger write would block forever, so the
/// launcher reports an error instead. Recipe files are a few KB.
const MAX_STDIN_FILE: usize = 64 * 1024;

/// Variables for Docker Compose, read from `config.env` and `.env`.
pub type Env = BTreeMap<String, String>;

/// A checkout of this repository.
#[derive(Debug)]
pub struct Project {
    root: PathBuf,
    /// Valid recipes sorted by name.
    pub recipes: Vec<Recipe>,
    /// Recipes that cannot be read or parsed, sorted by name.
    pub invalid: Vec<Invalid>,
}

/// A recipe file that cannot be read or parsed.
///
/// The launcher keeps it apart so that commands for the other recipes still work.
#[derive(Debug)]
pub struct Invalid {
    /// File name without `.toml`.
    pub name: String,
    /// Why the recipe cannot be used.
    pub error: anyhow::Error,
}

impl Project {
    /// Finds the checkout that contains the running executable.
    ///
    /// # Errors
    ///
    /// Returns an error if no directory above the executable contains
    /// `docker/common.yaml`, if `docker/defaults.toml` cannot be read or
    /// parsed, or if `recipes/` cannot be listed. Invalid recipes go to
    /// [`Project::invalid`] instead.
    pub fn locate() -> Result<Self> {
        let exe = std::env::current_exe().context("cannot find the path of this executable")?;
        let root = exe
            .ancestors()
            .skip(1)
            .find(|dir| dir.join(COMMON_FILE).is_file())
            .with_context(|| {
                format!(
                    "no directory above {} contains {COMMON_FILE}",
                    exe.display()
                )
            })?
            .to_path_buf();
        Self::read(root)
    }

    fn read(root: PathBuf) -> Result<Self> {
        let defaults = Settings::read(&root.join(DEFAULTS_FILE))?;
        let (recipes, invalid) = read_recipes(&root.join(RECIPES_DIR), &defaults)?;
        Ok(Self {
            root,
            recipes,
            invalid,
        })
    }

    /// Returns the recipe called `name`.
    ///
    /// # Errors
    ///
    /// Returns the recipe's parse error if it is invalid. Lists the available
    /// recipes in the error if `name` is unknown.
    pub fn recipe(&self, name: &str) -> Result<&Recipe> {
        if let Some(invalid) = self.invalid.iter().find(|invalid| invalid.name == name) {
            bail!("{:#}", invalid.error);
        }
        self.recipes
            .iter()
            .find(|recipe| recipe.name == name)
            .with_context(|| {
                let names: Vec<&str> = self
                    .recipes
                    .iter()
                    .map(|recipe| recipe.name.as_str())
                    .collect();
                format!(
                    "unknown model '{name}'; expected one of: {}",
                    names.join(", ")
                )
            })
    }

    /// Reads `config.env`, then `.env`, whose values take precedence.
    ///
    /// The variables also override the inherited environment of the commands
    /// that [`Project::docker_compose`] and [`Project::compose`] build.
    ///
    /// # Errors
    ///
    /// Returns an error if `.env` is missing, or if a file cannot be read or
    /// has a line that is not `KEY=VALUE`.
    pub fn env(&self) -> Result<Env> {
        let local = self.root.join(".env");
        if !local.is_file() {
            bail!(
                "missing {}; copy .env.example and fill it in",
                local.display()
            );
        }
        let mut env = Env::new();
        for path in [self.root.join("config.env"), local] {
            let text = fs::read_to_string(&path)
                .with_context(|| format!("cannot read {}", path.display()))?;
            parse_env(&text, &mut env).with_context(|| path.display().to_string())?;
        }
        Ok(env)
    }

    /// Returns a `docker compose` command that runs in the checkout with `env`.
    ///
    /// The command sets the checkout as the project directory. Compose then
    /// resolves relative paths in all Compose files against the checkout and
    /// names projects without a `name` field after it.
    pub fn docker_compose(&self, env: &Env) -> Command {
        let mut cmd = Command::new("docker");
        cmd.current_dir(&self.root)
            .envs(env)
            .arg("compose")
            .arg("--project-directory")
            .arg(&self.root);
        cmd
    }

    /// Returns a Compose command for `recipe` merged over the shared and runtime files.
    ///
    /// The command reads the recipe's Compose file from a pipe on its standard
    /// input (`-f -`), so it does not get the terminal's input. It sets `MODEL`
    /// and `REVISION` so recipe values can interpolate `${MODEL}` and `${REVISION}`.
    ///
    /// # Errors
    ///
    /// Returns an error if the recipe is invalid, if its Compose file is larger
    /// than 64 KiB, or if the pipe cannot be created or written.
    pub fn compose(&self, env: &Env, recipe: &Recipe) -> Result<Command> {
        let compose = recipe
            .compose(&self.root)
            .with_context(|| format!("invalid {RECIPES_DIR}/{}.toml", recipe.name))?
            .to_string();
        ensure!(
            compose.len() <= MAX_STDIN_FILE,
            "the Compose file of {} has {} bytes; the limit is {MAX_STDIN_FILE}",
            recipe.name,
            compose.len()
        );
        let (reader, mut writer) =
            std::io::pipe().context("cannot create a pipe for the Compose file")?;
        writer
            .write_all(compose.as_bytes())
            .context("cannot write the Compose file to the pipe")?;
        drop(writer);
        let runtime_file = match recipe.runtime() {
            Runtime::Vllm => "docker/vllm.yaml",
            Runtime::Flare => "docker/flare.yaml",
        };
        let mut cmd = self.docker_compose(env);
        cmd.stdin(reader)
            .env("MODEL", &recipe.model)
            .env("REVISION", recipe.revision())
            .args(["-f", COMMON_FILE, "-f", runtime_file, "-f", "-"]);
        Ok(cmd)
    }
}

/// Reads the recipes in `dir` merged over `defaults`, sorted by name.
///
/// Returns the valid recipes and, separately, the files that cannot be read or parsed.
fn read_recipes(dir: &Path, defaults: &Settings) -> Result<(Vec<Recipe>, Vec<Invalid>)> {
    let mut recipes = Vec::new();
    let mut invalid = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("cannot read {}", dir.display()))? {
        let path = entry
            .with_context(|| format!("cannot read {}", dir.display()))?
            .path();
        if path.extension().is_none_or(|extension| extension != "toml") {
            continue;
        }
        let Some(name) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        let recipe = Settings::read(&path).and_then(|settings| {
            Recipe::new(name.to_owned(), defaults, settings)
                .with_context(|| format!("invalid {}", path.display()))
        });
        match recipe {
            Ok(recipe) => recipes.push(recipe),
            Err(error) => invalid.push(Invalid {
                name: name.to_owned(),
                error,
            }),
        }
    }
    recipes.sort_by(|a, b| a.name.cmp(&b.name));
    invalid.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((recipes, invalid))
}

/// Adds the variables in an env file to `env`.
///
/// Each line is blank, a `#` comment or `KEY=VALUE`. The parser removes matching single or double
/// quotes around the value. It preserves variable references and trailing comments literally.
fn parse_env(text: &str, env: &mut Env) -> Result<()> {
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=').filter(|(key, _)| is_name(key)) else {
            bail!("line {}: expected KEY=VALUE", index + 1);
        };
        env.insert(key.to_owned(), unquote(value).to_owned());
    }
    Ok(())
}

/// Returns whether `key` is a valid shell variable name.
fn is_name(key: &str) -> bool {
    key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Removes one pair of matching quotes around `value`.
fn unquote(value: &str) -> &str {
    ['"', '\'']
        .into_iter()
        .find_map(|quote| value.strip_prefix(quote)?.strip_suffix(quote))
        .unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkout() -> Result<Project> {
        Project::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
    }

    #[test]
    fn flare_download_and_offline_server_select_the_same_signed_core() -> Result<()> {
        let project = checkout()?;
        let recipe = project.recipe("deepseek-v4.1-flash-1214")?;
        let download = crate::download(&project, &Env::new(), recipe);
        let args: Vec<_> = download
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(args.iter().any(|arg| arg == "docker/flare-download.yaml"));
        let start = args
            .iter()
            .position(|arg| arg == "download")
            .expect("flare download");

        let spec = recipe.compose(&project.root)?;
        let service = &spec["services"]["vllm"];
        let command: Vec<String> = serde_json::from_value(service["command"].clone())?;
        assert_eq!(command[0], "run");
        assert_eq!(args[start + 1], recipe.model);
        assert!(command[1..].starts_with(&args[start + 1..]));
        for (flag, value) in [
            ("--revision", recipe.revision()),
            ("--filename", "model.safetensors"),
            ("--gpus", "0,1"),
        ] {
            assert!(args.windows(2).any(|pair| pair == [flag, value]), "{flag}");
        }
        assert!(
            command
                .windows(2)
                .any(|pair| pair == ["--deployment", "gb202-tp2-dcp2"])
        );
        assert!(
            command
                .windows(2)
                .any(|pair| pair == ["--api-key-file", "/run/secrets/api_key"])
        );
        assert!(command.iter().any(|flag| flag == "--offline"));
        assert!(command.iter().all(|flag| flag != "--dtype"));
        assert_eq!(
            service["deploy"]["resources"]["reservations"]["devices"][0]["count"],
            2
        );
        Ok(())
    }

    #[test]
    fn vllm_keeps_defaults_overrides_and_hugging_face_downloads() -> Result<()> {
        let project = checkout()?;
        assert!(project.invalid.is_empty(), "{:?}", project.invalid);
        let recipe = project.recipe("deepseek-v4-flash-0731")?;
        let download = crate::download(&project, &Env::new(), recipe);
        assert!(download.get_args().any(|arg| arg == "docker/download.yaml"));
        let spec = recipe.compose(&project.root)?;
        let command: Vec<String> =
            serde_json::from_value(spec["services"]["vllm"]["command"].clone())?;
        assert_eq!(command[0], recipe.model);
        assert!(
            command
                .windows(2)
                .any(|pair| pair == ["--dtype", "bfloat16"])
        );
        assert!(
            command
                .windows(2)
                .any(|pair| pair == ["--max-num-batched-tokens", "6144"])
        );
        assert!(command.iter().all(|flag| flag != "--offline"));
        Ok(())
    }

    #[test]
    fn flare_rejects_ambiguous_downloads_and_vllm_templates() -> Result<()> {
        for extra in [
            "gpus = 'all'",
            "gpus = 2\nargs.filename = 'other'",
            "gpus = 2\nchat-template = 'file'",
        ] {
            let settings =
                toml::from_str(&format!("runtime = 'flare'\nmodel = 'org/core'\n{extra}"))?;
            assert!(Recipe::new("test".into(), &Settings::default(), settings).is_err());
        }
        Ok(())
    }
}
