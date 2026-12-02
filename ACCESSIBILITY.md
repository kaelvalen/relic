# Accessibility

## Commitment

RELIC is a Python library, command-line experiment suite, documentation set, and
LaTeX paper. We aim to keep its documentation, terminal interfaces, and
published research artifacts readable and usable with assistive technologies and
in low-resource environments.

## Supported Environments

- **Library and test suite**: Runs in standard terminal and Python environments
  (Python 3.10+) on Linux, macOS, and Windows. The unit test suite runs on CPU
  with no GPU, model download, or graphical interface required.
- **Documentation**: Project documentation (`README.md`, `CONTRIBUTING.md`,
  `CHANGES.md`, and `docs/`) is written in plain Markdown with standard heading
  hierarchy and tables.
- **Research findings**: All current quantitative findings are published in
  plain CSV tables under [`paper/findings/`](paper/findings/README.md) alongside
  the plain LaTeX source in [`paper/main.tex`](paper/main.tex).

## Known Limitations

- **Mermaid diagram in README**: `README.md` includes a Mermaid flowchart of the
  read and write paths. Screen-reader support depends on the Markdown renderer;
  the bullet points directly below the diagram describe the same flow in plain
  text.
- **Figures and plots**: Compiled PDF figures in `paper/` and matplotlib charts
  produced by experiment scripts have not been audited for full PDF tagging,
  embedded alt text, or color-independent palettes. The underlying measurements
  are available in plain text under `paper/findings/`.
- **Experiment CLI logs**: Training and evaluation scripts under `experiments/`
  print plain-text progress output and have not been formally tested with screen
  readers.
- **Language coverage**: The default relation router and evaluation benchmarks
  operate in English only, as documented in [README.md](README.md#limitations).

## Reporting Barriers

If you run into an accessibility barrier in the documentation, terminal output,
code, or paper artifacts, please open an issue at
[https://github.com/kaelvalen/relic/issues](https://github.com/kaelvalen/relic/issues)
or email `yintsukuyomi@proton.me`. Including your operating system, terminal or
viewer, assistive technology (if applicable), and the specific file or output
helps us address the issue faster.
