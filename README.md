<div align="center">

<a href="#-live-cpm--pert-schedule-engine">
  <img src="docs/assets/hero-banner.jpg" alt="PERT &amp; Critical Path Analyzer — Vision • Review Gate • Critical Path" width="100%" />
</a>

<br /><br />

<img src="docs/assets/pipeline-blueprint.svg" alt="5-Stage Pipeline: Vision + OCR → Graph Rebuild → Human Review Gate → Topology Validation → CPM / PERT Engine" width="900" />

<br /><br />

<!-- Language Switcher -->
<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-🇺🇸_English-3b82f6?style=for-the-badge" alt="English README" /></a>
  <a href="README.ar.md"><img src="https://img.shields.io/badge/اللغة-🇸🇦_العربية-f59e0b?style=for-the-badge&labelColor=0b0f17" alt="Arabic README" /></a>
</p>

<!-- Telemetry & Build Badges -->
<p>
  <a href="https://github.com/Dev-KAIDO/PERT-Critical-Path-Analyzer/actions"><img src="https://img.shields.io/github/actions/workflow/status/Dev-KAIDO/PERT-Critical-Path-Analyzer/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI%20Pipeline" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Version-0.1.0--alpha-3b82f6?style=flat-square" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Desktop-PySide6_Qt6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6" />
  <img src="https://img.shields.io/badge/Vision-OpenCV_%2B_Tesseract_%28EN%2FAR%29-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV + Tesseract" />
  <img src="https://img.shields.io/badge/Unit_Tests-1%2C231_Passed-10b981?style=flat-square&logo=pytest&logoColor=white" alt="1231 Unit Tests Passing" />
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square" alt="MIT License" /></a>
</p>

<!-- Navigation Rail -->
<p>
  <a href="#-the-evidence-review-gate"><b>🛡️ Review Gate</b></a> •
  <a href="#-live-cpm--pert-schedule-engine"><b>📐 CPM &amp; PERT</b></a> •
  <a href="#-inside-the-desktop-studio"><b>🖥️ Live UI Tour</b></a> •
  <a href="#-entry-modes--exports"><b>⚡ Workflows</b></a> •
  <a href="#-layered-architecture"><b>🏗️ Architecture</b></a> •
  <a href="#-quick-start"><b>🚀 Quick Start</b></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

> [!IMPORTANT]
> **Read the evidence. Respect the uncertainty. Trust the validated graph.**
> Unlike naive OCR converters that silently guess missing arrows or blurry durations, **PERT & Critical Path Analyzer** stops ambiguous extractions at an explicit **Human Review Gate** — ensuring CPM/PERT schedules are computed *only* from verified topology (`TRUST: AUTHORITATIVE`).

**PERT & Critical Path Analyzer** is a bilingual (**English / Arabic**, **LTR / RTL**) engineering desktop studio and CLI tool built with **PySide6**, **OpenCV**, **Tesseract OCR**, and **NetworkX**. It reconstructs both **AON** (Activity-on-Node) and **AOA** (Activity-on-Arrow) project network diagrams from PNG/JPEG images — or builds them interactively from scratch — validates graph integrity, computes deterministic **CPM** & probabilistic three-point **PERT**, and exports authoritative multi-format reports.

---

## 🛡️ The Evidence Review Gate

<div align="center">
  <img src="docs/assets/review-gate-flow.jpg" alt="CV + OCR Scan → Review Gate → Validated Schedule or Human Verify" width="100%" />
</div>

<br />

<table>
  <tr>
    <th width="50%">⚠️ Naive Diagram-to-Schedule Tools</th>
    <th width="50%">✅ PERT Analyzer Review Gate</th>
  </tr>
  <tr>
    <td valign="top">
      <ul>
        <li>Silently drop faint arrowheads or isolated activities without warning.</li>
        <li>Guess ambiguous OCR activity IDs or durations to look "finished".</li>
        <li>Produce confident-looking critical paths built on broken dependencies.</li>
      </ul>
    </td>
    <td valign="top">
      <ul>
        <li>Surfaces isolated activities, cycle risks, and low-confidence durations in the <b>Review Center</b>.</li>
        <li>Supports inspectable evidence previews, confidence badges, and undoable human corrections.</li>
        <li>Locks authoritative CPM/PERT results until every review check passes validation.</li>
      </ul>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

## 📐 Live CPM & PERT Schedule Engine

<div align="center">
  <img src="docs/assets/cpm-dag-animated.svg" alt="Animated Critical Path DAG Model and CPM/PERT Formulas" width="100%" />
</div>

<br />

The analytical domain layer (`pert_analyzer/analysis/`) separates deterministic **CPM** scheduling (`cpm_engine.py`) from probabilistic **PERT** modeling (`pert_engine.py`) while sharing the validated `GraphModel`:

| Engine | Core Computations | Key Outputs & Safeguards |
| :---: | :--- | :--- |
| **CPM Engine** (`cpm_engine.py`) | Forward pass (`ES`, `EF`), Backward pass (`LS`, `LF`), Total Float (`LS - ES`), Free Float | Project duration, **all** critical paths (not just one), critical activity set, deterministic tie handling |
| **PERT Engine** (`pert_engine.py`) | Expected time $T_E = \frac{O + 4M + P}{6}$, Variance $\sigma^2 = (\frac{P - O}{6})^2$, Normal CDF Z-score (`math.erf`) | Missing three-point estimates surface cleanly as `PERT_REVIEW_REQUIRED` — never invented silently |
| **Validation** (`validation/`) | Topological sort, cycle detection, unreachable/isolated node checks, AON/AOA invariants | Explicit `VALID` / `REVIEW` status before results are marked authoritative |

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

## 🖥️ Inside the Desktop Studio

Real screenshots from the PySide6 desktop application (`docs/ui_review/final/`) featuring **English / Arabic (RTL)** switching, dark engineering telemetry cards, and a 5-stage live progress bar:

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/01_analyze.png">
        <img src="docs/ui_review/final/01_analyze.png" alt="Analyze Workspace — CV + OCR Diagram Ingestion" width="100%" />
      </a>
      <p align="center"><b>1 · Analyze Workspace (CV + OCR)</b><br /><sub>Ingests PNG/JPEG diagrams (including Arabic &amp; English AON networks) with zoom controls and metadata inspection.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/03_review.png">
        <img src="docs/ui_review/final/03_review.png" alt="Review Center — Verified 22/22 Activities, 51/51 Dependencies, 22/22 Durations" width="100%" />
      </a>
      <p align="center"><b>2 · Review Center (Evidence Gate)</b><br /><sub>Tracks Activity, Dependency, and Duration review completion (<code>22/22</code> · <code>51/51</code> · <code>22/22</code>) before unlocking validation.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/05_results_overview.png">
        <img src="docs/ui_review/final/05_results_overview.png" alt="Results Overview — 54 Days, 16 Critical Paths, Trust Authoritative" width="100%" />
      </a>
      <p align="center"><b>3 · Authoritative Results Dashboard</b><br /><sub>Displays <code>TRUST: AUTHORITATIVE</code>, project duration (<code>54 days</code>), critical path count (<code>16</code>), and schedule health.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/13_network_builder_populated.png">
        <img src="docs/ui_review/final/13_network_builder_populated.png" alt="Manual Network Builder — Live AON Canvas and CPM Inspector" width="100%" />
      </a>
      <p align="center"><b>4 · Interactive Network Builder</b><br /><sub>Construct AON networks manually with live topological rendering, relationship chips, and real-time <code>ES/EF/LS/LF</code> inspection.</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 More Studio Views: Interactive Critical Path Graph &amp; 3-Point PERT Estimator</b></summary>

<br />

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/07_results_network.png">
        <img src="docs/ui_review/final/07_results_network.png" alt="Results Network Graph with Highlighted Critical Path" width="100%" />
      </a>
      <p align="center"><b>Interactive Critical Path Graph</b><br /><sub>Zoomable DAG canvas with <i>Focus critical path</i> highlighting and per-node float telemetry.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/ui_review/final/10_results_pert.png">
        <img src="docs/ui_review/final/10_results_pert.png" alt="PERT Three-Point Estimator Table" width="100%" />
      </a>
      <p align="center"><b>Three-Point PERT Estimator</b><br /><sub>Honest <code>O / M / P</code> entry table that switches seamlessly from deterministic CPM to probabilistic PERT.</sub></p>
    </td>
  </tr>
</table>

</details>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

## ⚡ Entry Modes & Exports

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>🖼️ Diagram Vision (AON / AOA)</h3>
      <ul>
        <li>Adaptive preprocessing, shape detection &amp; arrowhead evidence resolution.</li>
        <li>Zone-based Activity ID &amp; duration sub-crop OCR via Tesseract (<code>eng</code> + <code>ara</code>).</li>
        <li>Automatic <b>AON</b> vs <b>AOA</b> diagram classification &amp; graph reconstruction.</li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h3>🧱 Manual Network Builder</h3>
      <ul>
        <li>Bypass OCR anytime to build or edit networks directly in the desktop UI.</li>
        <li>Add activities, durations &amp; predecessor lists with instant cycle checks.</li>
        <li>Inspect every node's <code>ES</code>, <code>EF</code>, <code>LS</code>, <code>LF</code>, and float on click.</li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h3>📤 CLI &amp; 4-Format Exports</h3>
      <ul>
        <li>Headless pipeline execution via <code>pert-analyzer --cli --image ...</code>.</li>
        <li>Coordinated worker-safe <code>ExportManager</code> outputs: <b>JSON</b>, <b>CSV</b>, <b>Excel</b> (<code>xlsxwriter</code>), and <b>PDF</b> (<code>fpdf2</code>).</li>
        <li>SQLite persistence &amp; explainability trace metadata.</li>
      </ul>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

## 🏗️ Layered Architecture

Built with strict unidirectional dependencies across four layers (see [`ARCHITECTURE.md`](ARCHITECTURE.md)):

```mermaid
flowchart TB
  subgraph PRES["Presentation Layer · PySide6 (pert_analyzer/gui/)"]
    ANALYZE["Analyze &amp; Upload"]
    REVIEW["Review Center Gate"]
    BUILD["Manual Network Builder"]
    RES["Results Dashboard &amp; Graph"]
  end

  subgraph APP["Application &amp; Pipeline Layer (pert_analyzer/pipeline/)"]
    ORCH["EndToEndAnalyzer &amp; AnalysisOrchestrator"]
    REVAPI["HumanReview &amp; Review API"]
  end

  subgraph DOM["Domain Layer — Zero GUI Dependencies"]
    GRAPH["GraphBuilder &amp; Validation Engine"]
    CPM["CPMEngine (ES/EF/LS/LF, Float)"]
    PERT["PERTEngine (O/M/P, Variance, Z)"]
  end

  subgraph INFRA["Vision, OCR &amp; Reporting Infrastructure"]
    CV["OpenCV Preprocessing, Shapes &amp; Arrows (cv/)"]
    OCR["Tesseract EN/AR &amp; Zone OCR (ocr/)"]
    EXP["ExportManager: JSON · CSV · Excel · PDF (reporting/)"]
  end

  ANALYZE --> ORCH
  BUILD --> GRAPH
  ORCH --> CV & OCR --> GRAPH --> REVAPI
  REVAPI --> REVIEW
  REVIEW --> CPM & PERT --> RES
  RES --> EXP
```

<details>
<summary><b>📂 Package Map &amp; Ground-Truth Benchmark</b></summary>

```text
pert_analyzer/
├── analysis/       # Independent CPMEngine & PERTEngine mathematical layers
├── benchmark/      # Ground-truth evaluation & skew reporting harness
├── config/         # Config manager & structured logging setup
├── core/           # Pure dataclasses (Activity, GraphModel, DiagramType) & interfaces
├── cv/             # Preprocessing, shape/arrow detection, AON/AOA reconstruction & spatial association
├── graph/          # NetworkX graph builder & adapter
├── gui/            # PySide6 dark engineering studio, RTL/LTR localization & worker threads
├── ocr/            # Tesseract OCR integration (eng/ara) & region cropping
├── persistence/    # Serialization & CSV handlers
├── pipeline/       # EndToEndAnalyzer, HumanReview gate, progress & debug exports
├── reporting/      # Coordinated JSON, CSV, Excel (xlsxwriter) & PDF (fpdf2) exporters
├── validation/     # Topology, cycle & graph invariant validation
└── visualization/  # Diagram/network rendering utilities
```

</details>

<p align="center">
  <img src="docs/assets/blueprint-divider.svg" alt="" width="100%" />
</p>

## 🚀 Quick Start

### 1. Install System OCR *(required for image scanning)*
- **Windows:** Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (select English & Arabic language data if scanning bilingual diagrams).
- **Debian / Ubuntu:**
  ```bash
  sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-ara
  ```

### 2. Install & Run

```bash
# Clone the repository
git clone https://github.com/Dev-KAIDO/PERT-Critical-Path-Analyzer.git
cd PERT-Critical-Path-Analyzer

# Create virtual environment and install all extras (GUI, OCR, Reports, Dev)
python -m venv .venv
.venv\Scripts\activate         # Windows
# source .venv/bin/activate    # Linux / macOS

python -m pip install -e ".[all]"

# Launch the Desktop Studio
pert-analyzer

# Or analyze a diagram headlessly via CLI
pert-analyzer --cli --image path/to/diagram.png --log-level INFO
```

<details>
<summary><b>⚙️ CLI Arguments &amp; Verification Commands</b></summary>

- **CLI Options (`pert_analyzer/main.py`):** `--cli`, `--image <path>`, `--config <path>`, `--log-level {DEBUG,INFO,WARNING,ERROR}`, `--log-file <path>`, `--version`
- **Run Unit Tests (`1,231` tests):**
  ```bash
  python -m pytest tests/unit
  ```
- **Run Full Suite Headless (Unit + Integration + PySide6 GUI Tests, as in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):**
  ```bash
  QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m pytest
  ruff check pert_analyzer tests
  ```

</details>

---

<div align="center">

<p>
  <b>Built with 📐 by <a href="https://github.com/Dev-KAIDO">Dev-KAIDO</a></b> • Released under the <a href="pyproject.toml"><b>MIT License</b></a> • <a href="ARCHITECTURE.md"><b>Architecture Guide</b></a>
</p>

<sub>Read the evidence. Respect the uncertainty. Trust the validated graph. ⭐</sub>

</div>
