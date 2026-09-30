# SkySIM

## Description

Simulation study of how a mobile network can detect drones that fly with an ordinary SIM card, using only the measurement reports that connected devices already send. A phone on the street hears one or two cells clearly, while a drone above the rooftops hears many cells at almost the same level. SkySIM simulates this with the 3GPP TR 36.777 aerial channel model in 57-cell urban and rural networks, trains three classifiers on six features derived from the reports, and estimates how far 6G base stations could sense drones that carry no SIM at all (integrated sensing and communication, ISAC), with Split Airport as a case study.

Written for the Ericsson Nikola Tesla Award for the Best Student Paper in ICT, academic year 2025/2026.

## Key results

- Drones at 30 m and above are detected with 97 to 100% probability when 1% of ground users are wrongly flagged.
- Only 14% of drones at 15 m are detected from a single report (about 15% in the separate averaging test set), but averaging 16 consecutive reports raises this to 94% (under optimistic, independent reports).
- A detector trained in a city flags 9% of ground users in a rural network, so each environment and frequency band needs its own training data.
- In the urban network, indoor users on floors 9 to 11 are flagged in 8% of cases by the random forest, compared with 1% of ordinary ground users.
- A 3.5 GHz base station could sense a small drone at roughly 1.3 to 6.5 km before clutter losses; mapped sites near Split Airport cover 27 to 61% of its approach path.

## Visuals

<p align="center">
  <img width="45%" src="figures/fig1_features.png" alt="SkySIM - Measurements by height"/>

  <img width="45%" src="figures/fig2_detection.png" alt="SkySIM - Detection by height"/>

  <img width="45%" src="figures/fig3_time.png" alt="SkySIM - Averaging consecutive reports"/>

  <img width="45%" src="figures/fig4_split.png" alt="SkySIM - Split Airport approach path"/>
</p>

## Attribution

**Created by: Jakov Jakovac**

Big thanks to _[OpenStreetMap](https://www.openstreetmap.org/)_ contributors for the tower and runway data, and to the 3GPP working groups whose channel models (TR 36.777, TR 38.901) the simulation implements :)

## License [![GPL v3][gpl-shield]][gpl]

[gpl]: https://www.gnu.org/licenses/gpl-3.0
[gpl-shield]: https://img.shields.io/badge/License-GPLv3-blue.svg

The code is licensed under the [GNU General Public License v3.0][gpl], so every modified version has to stay open source as well.

The OpenStreetMap data in `data/osm/` is © OpenStreetMap contributors and available under the [Open Database License](https://opendatacommons.org/licenses/odbl/).

## How to run

### Prerequisites

- Python 3.10+
- pip (a virtual environment is recommended)

### Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install the package and its dependencies:
   ```bash
   pip install -e .
   ```

Tested with Python 3.12, NumPy 2.x, scikit-learn 1.9, pandas 3.0 and Matplotlib 3.x. A different scikit-learn version can shift the random forest results slightly.

### Reproducing the paper

3. Run all experiments (about 80 s on a six-core laptop). This writes `results/results.json`:
   ```bash
   python scripts/run_simulation.py
   ```
4. Draw the four figures into `figures/` and print the Split Airport coverage numbers:
   ```bash
   python scripts/plot_figures.py
   ```
5. Optionally refresh the OpenStreetMap data (the committed files were fetched on 30 Sep 2026, so the current map may differ):
   ```bash
   python scripts/fetch_osm.py
   ```

The random seed is fixed, so steps 3 and 4 reproduce the numbers in the paper.

### Project structure

- `skysim/scenarios.py`: network layouts from TR 36.777.
- `skysim/antenna.py`: base-station antenna pattern and downtilt.
- `skysim/channel.py`: line-of-sight probability, path loss, shadowing and building entry loss.
- `skysim/reports.py`: simulated measurement reports and the six features.
- `skysim/dataset.py`: labelled ground users, drones and high-floor test users.
- `skysim/detection.py`: classifiers and the 1% false-alarm operating point.
- `skysim/radar.py`: noise-limited ISAC sensing range.
- `skysim/experiments.py`: every experiment in the paper.
- `scripts/`: entry points for running, plotting and fetching data.

## How to contribute

Contributions are welcome, whether it's a bug report, an idea, a documentation improvement or a code change. Below are guidelines to make the process smooth for everyone.

### Reporting bugs & suggesting ideas

- Search existing issues before opening a new one to avoid duplicates.
- Create a new issue and include:
  - A clear title and description of the problem or idea.
  - Steps to reproduce (for bugs) and expected vs actual behavior.
  - Environment details (OS, Python version, package versions) if relevant.
  - Attach plots, logs or result files when helpful.
- Use labels if available (bug, enhancement, question, docs).

### Contributing code (pull requests)

1. Fork the repository and create a feature branch from `main`:
   - Branch name example: `feat/umi-scenario` or `fix/rural-los-probability`.
2. Follow the project coding style:
   - Keep modules small and focused, reuse existing helpers, and comment only non-obvious decisions such as 3GPP table references.
3. Run the simulation and the plots locally before creating a PR, and check that unchanged experiments still reproduce `results/results.json`.
4. Commit messages should be concise and descriptive. Reference related issue numbers in the PR or commit message.
5. Open a pull request against the `main` branch and include:
   - A summary of changes, why they were made, and how they affect the results.
   - Updated figures if the results change.
   - Links to related issues.

### Pull request checklist

- [ ] The simulation runs and the figures build locally.
- [ ] Changed results are explained in the PR.
- [ ] No sensitive data (passwords, secrets, personal paths) included.

### Non-code contributions

- Other improvements such as validation against real measurements, new scenarios or better documentation are welcome. Open issues or PRs just like for code.
- Propose larger ideas in an issue first so the maintainer can give feedback before an implementation.

### Review process

- The maintainer will review PRs, request changes if necessary, and merge when ready.
- Please be responsive to review comments, small follow-ups are common.

### Communication & conduct

- Be respectful and constructive. This project follows the license in the repository; if a Code of Conduct is added later, contributors must follow it.

Thank you for helping improve SkySIM, every contribution helps!
