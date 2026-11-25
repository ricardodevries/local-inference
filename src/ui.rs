//! Tables go to standard output. The menu and confirmation prompt use standard error.
//!
//! The prompts use [`Term::read_key_raw`] to handle Ctrl-C as a keypress.
//! This lets the menu restore the cursor before exiting.

use std::io::{self, IsTerminal};

use anyhow::{Result, bail};
use console::{Alignment, Key, Term, measure_text_width, pad_str, style, truncate_str};

/// Space between table columns.
const GAP: &str = "   ";

/// Returns whether both stdin and stderr are terminals.
pub fn interactive() -> bool {
    io::stdin().is_terminal() && io::stderr().is_terminal()
}

/// Prints `rows` to standard output in aligned columns under a bold `header`.
///
/// Padding uses the visible width of each cell, excluding ANSI styles.
pub fn table<const N: usize>(header: [&str; N], rows: &[[String; N]]) {
    let mut widths = header.map(measure_text_width);
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(measure_text_width(cell));
        }
    }
    let header = header.map(|title| style(title).bold().to_string());
    for row in std::iter::once(&header).chain(rows) {
        let cells: Vec<_> = row
            .iter()
            .zip(widths)
            .map(|(cell, width)| pad_str(cell, width, Alignment::Left, None))
            .collect();
        println!("{}", cells.join(GAP).trim_end());
    }
}

/// Asks the user to pick one of `items`, given as name and description pairs.
///
/// Move with the up and down arrows, Tab, `j` or `k`. Select with Enter or Space.
/// Cancel with Esc, `q` or Ctrl-C.
/// Returns the index of the chosen item.
///
/// # Errors
///
/// Returns an error if the user cancels or the terminal cannot be read or written.
///
/// # Panics
///
/// Panics if `items` is empty.
pub fn select(prompt: &str, items: &[(&str, &str)]) -> Result<usize> {
    let term = Term::stderr();
    term.hide_cursor()?;
    let chosen = pick(&term, prompt, items);
    term.show_cursor()?;
    let index = chosen?;
    term.write_line(&answered(prompt, items[index].0))?;
    Ok(index)
}

/// Draws the menu for [`select`] and moves the cursor until the user decides.
fn pick(term: &Term, prompt: &str, items: &[(&str, &str)]) -> Result<usize> {
    let width = items
        .iter()
        .map(|(name, _)| measure_text_width(name))
        .max()
        .unwrap_or(0);
    // A line that wraps would take two rows, and `clear_last_lines` would leave one behind.
    let columns = usize::from(term.size().1);
    let count = items.len();
    let mut cursor = 0;
    loop {
        term.write_line(&question(prompt))?;
        for (index, (name, description)) in items.iter().enumerate() {
            let name = pad_str(name, width, Alignment::Left, None);
            let (marker, name) = if index == cursor {
                (style("❯").cyan(), style(name).cyan())
            } else {
                (style(" "), style(name))
            };
            let line = format!(
                "{} {}{GAP}{}",
                marker.for_stderr(),
                name.for_stderr(),
                style(description).dim().for_stderr()
            );
            term.write_line(&truncate_str(&line, columns, "…"))?;
        }
        let key = term.read_key_raw();
        term.clear_last_lines(count + 1)?;
        match key? {
            Key::ArrowUp | Key::BackTab | Key::Char('k') => cursor = (cursor + count - 1) % count,
            Key::ArrowDown | Key::Tab | Key::Char('j') => cursor = (cursor + 1) % count,
            Key::Enter | Key::Char(' ') => return Ok(cursor),
            Key::Escape | Key::CtrlC | Key::Char('q') => bail!("cancelled"),
            _ => {}
        }
    }
}

/// Asks a yes/no question that defaults to no.
///
/// # Errors
///
/// Returns an error if the terminal cannot be read or written.
pub fn confirm(prompt: &str) -> Result<bool> {
    let term = Term::stderr();
    term.write_str(&format!(
        "{} {} ",
        question(prompt),
        style("[y/N]").dim().for_stderr()
    ))?;
    let yes = loop {
        match term.read_key_raw()? {
            Key::Char('y' | 'Y') => break true,
            Key::Char('n' | 'N' | 'q') | Key::Enter | Key::Escape | Key::CtrlC => break false,
            _ => {}
        }
    };
    term.clear_line()?;
    term.write_line(&answered(prompt, if yes { "yes" } else { "no" }))?;
    Ok(yes)
}

/// Formats an open question.
fn question(prompt: &str) -> String {
    format!(
        "{} {}",
        style("?").cyan().for_stderr(),
        style(prompt).bold().for_stderr()
    )
}

/// Formats a question and the user's answer.
fn answered(prompt: &str, answer: &str) -> String {
    format!(
        "{} {} {} {}",
        style("✔").green().for_stderr(),
        style(prompt).bold().for_stderr(),
        style("·").dim().for_stderr(),
        style(answer).cyan().for_stderr()
    )
}
