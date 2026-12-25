// Questions for the person at the terminal, each with a default that Enter takes. Without a terminal (a script, a
// pipe) or with --yes, nothing is asked and the defaults are used.

use anyhow::Result;
use std::io::{BufRead, IsTerminal, Write};

/// Whether questions can be asked: a person at a terminal, and not told to take the defaults.
pub fn interactive(yes: bool) -> bool {
    !yes && std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// One of several answers, by number or by its name; Enter takes `default`. Each option is (name, what it means).
pub fn choose(question: &str, options: &[(String, String)], default: usize) -> Result<usize> {
    println!("\n{question}");
    let w = options.iter().map(|(n, _)| n.len()).max().unwrap_or(0);
    let digits = options.len().to_string().len();
    for (i, (name, about)) in options.iter().enumerate() {
        let mark = if i == default { "  (default)" } else { "" };
        println!("  {:>digits$}) {name:<w$}  {about}{mark}", i + 1);
    }
    loop {
        let Some(answer) = read(&format!("Choice [{}]: ", default + 1))? else { return Ok(default) };
        if answer.is_empty() {
            return Ok(default);
        }
        if let Some(i) = answer.parse::<usize>().ok().filter(|n| (1..=options.len()).contains(n)) {
            return Ok(i - 1);
        }
        if let Some(i) = options.iter().position(|(n, _)| n.eq_ignore_ascii_case(&answer)) {
            return Ok(i);
        }
        println!("  Type a number from 1 to {}, or press Enter for {}.", options.len(), options[default].0);
    }
}

/// A whole number from `min` to `max`; Enter takes `default`.
pub fn number(question: &str, min: u32, max: u32, default: u32) -> Result<u32> {
    loop {
        let Some(answer) = read(&format!("\n{question} [{default}]: "))? else { return Ok(default) };
        if answer.is_empty() {
            return Ok(default);
        }
        if let Some(n) = answer.parse::<u32>().ok().filter(|n| (min..=max).contains(n)) {
            return Ok(n);
        }
        println!("  Type a number from {min} to {max}, or press Enter for {default}.");
    }
}

pub fn yes_no(question: &str, default: bool) -> Result<bool> {
    loop {
        let Some(answer) = read(&format!("\n{question} [{}]: ", if default { "Y/n" } else { "y/N" }))? else { return Ok(default) };
        match answer.to_lowercase().as_str() {
            "" => return Ok(default),
            "y" | "yes" => return Ok(true),
            "n" | "no" => return Ok(false),
            _ => println!("  Type y or n, or press Enter for {}.", if default { "yes" } else { "no" }),
        }
    }
}

/// A line from the person, trimmed; None at the end of input.
fn read(prompt: &str) -> Result<Option<String>> {
    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line)? == 0 {
        println!();
        return Ok(None);
    }
    Ok(Some(line.trim().to_string()))
}
