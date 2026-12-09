# Cross-Site Classification of Building Use from Electricity Load Shapes

**Aashish Acharya · CSC 6740 Data Mining · Georgia State University · Fall 2026 · Individual project**

Can the hourly electricity *load shape* of a non-residential building tell us its primary use
(education, office, entertainment, public services, lodging), and how well does that work at a
**site the model has never seen**? This project answers both questions on the Building Data
Genome Project 2 (BDG2) dataset and measures how much conventional random cross-validation
overstates performance compared with leave-one-site-out validation.

Everything in the paper and the slides (every number, figure, and table) is produced by the
code in this folder from the official BDG2 files.

---

## 1. What is in this folder

| Path | What it is |
|---|---|
| `run_pipeline.py` | **The one script to run.** Executes the whole study end to end. |
| `bdg2_usecls/config.py` | Every path, URL, checksum, threshold, and model setting in one place. |
| `bdg2_usecls/download.py` | Downloads the two BDG2 files and verifies their SHA-256 checksums. |
| `bdg2_usecls/data.py` | Loads the data and applies the building/class selection rules (the "funnel"). |
| `bdg2_usecls/cleaning.py` | Documented cleaning rules (DST hours, zero runs, flat-lines, spikes, short-gap interpolation) with an audit count per rule. |
| `bdg2_usecls/features.py` | Converts each building's 17,544-hour series into 50 load-shape features. |
| `bdg2_usecls/models.py` | The four classifiers (majority baseline, logistic regression, decision tree, random forest). |
| `bdg2_usecls/evaluation.py` | Random CV vs. leave-one-site-out, metrics, site-level bootstrap, permutation importance, site-count curve. |
| `bdg2_usecls/nested_cv.py` | Nested cross-validation: hyperparameter grids, nested leave-one-site-out (inner GroupKFold over sites) and nested random CV. |
| `run_nested_cv.py` | Runs only the nested cross-validation from `results/features.csv` (also the last stage of `run_pipeline.py`). |
| `bdg2_usecls/clustering.py` | k-means clustering of weekday profiles compared with the labels. |
| `bdg2_usecls/plots.py` | Every figure (one function per figure). |
| `notebooks/BDG2_project_colab.ipynb` | Google Colab / Jupyter notebook: runs the pipeline and walks through every result. |
| `results/figures/` | All figures (`.png` for slides, `.pdf` for the paper). |
| `results/tables/` | All result tables as CSV. |
| `results/metrics.json` | Headline numbers in one file. |
| `results/features.csv` | The final feature matrix (1,217 buildings × 50 features + label + site). |
| `results/run_log.txt` | Console log of the run that produced the submitted results. |
| `paper/` | IEEE conference paper: `main.tex`, `references.bib`, `figures/`, and the compiled `main.pdf`. |
| `presentation/` | Slide deck `BDG2_building_use_presentation.pptx` (speaker notes inside each slide), a PDF copy, and `build_deck.js`, which regenerates the deck from `results/`. |
| `requirements.txt` | Python packages. |

`data/raw/` is created by the download step and is not part of the submission (174 MB).

---

## Key results (full run, seed 42)

| Model | Random 5-fold CV macro-F1 | Leave-one-site-out macro-F1 |
|---|---|---|
| Majority baseline | 0.123 | 0.123 |
| Logistic regression | 0.569 | **0.408** |
| Decision tree (depth 4) | 0.455 | 0.331 |
| Random forest | **0.611** | 0.388 |

* Random-forest gap (random − LOSO): **0.223**, 95% site-bootstrap CI 0.032 to 0.305.
* Best-transferring classes: lodging and education. Public services: recall 0.65 at site Rat under random CV, 0.00 when Rat is held out.
* The 24-hour weekday profile is by far the most transferable feature group.
* The same 50 features predict the *site* with balanced accuracy 0.54 (chance 0.07): random CV can exploit site signatures.

**Nested cross-validation** (hyperparameters tuned in an inner loop that never sees the outer test
fold; for LOSO the inner loop is GroupKFold over the training sites):

| Model | Random CV, nested | LOSO, nested | Gap [95% site-bootstrap CI] |
|---|---|---|---|
| Logistic regression | 0.570 | **0.411** | 0.159 [0.024, 0.231] |
| Decision tree | 0.502 | 0.331 | 0.171 [0.043, 0.249] |
| Random forest | **0.605** | 0.393 | 0.212 [0.017, 0.306] |

Tuning moves every score by at most 0.05, so the gap is not caused by untuned models.

---

## 2. Run it on your own computer (macOS, Windows, or Linux)

You need Python 3.10 or newer and about 1 GB of free disk space and 4 GB of RAM.

### Step 1: open a terminal in this folder

* macOS: open **Terminal**, type `cd ` (with a space), drag the project folder into the window, press Enter.
* Windows: open the folder in File Explorer, click the address bar, type `cmd`, press Enter.

### Step 2: create an isolated Python environment (recommended)

Option A, plain Python:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Option B, Anaconda (you already have it installed):

```bash
conda create -n bdg2 python=3.11 -y
conda activate bdg2
pip install -r requirements.txt
```

### Step 3: run the pipeline

```bash
python run_pipeline.py --quick     # optional smoke test, about 4 minutes
python run_pipeline.py             # the full study, about 45 minutes on a 4-core laptop
python run_nested_cv.py            # optional: redo only the nested CV (about 15 minutes)
```

The first run downloads `metadata.csv` (0.3 MB) and `electricity.csv` (174 MB) from the official
BDG2 GitHub repository into `data/raw/` and checks their checksums. Later runs reuse them.

The console prints ten stages:

```
1/10 Download and load BDG2
2/10 Clean hourly series
3/10 Select buildings and build features
4/10 Exploratory figures
5/10 Train and evaluate classifiers
6/10 Site-level bootstrap
7/10 Permutation importance and model interpretation
8/10 k-means clustering of weekday profiles
9/10 Robustness: coverage threshold, site standardisation, number of sites
10/10 Nested cross-validation (hyperparameters tuned in inner folds)
Done.
```

### Step 4: look at the results

* Figures: `results/figures/fig01_...png` to `fig15_...png`
* Main table: `results/tables/main_results.csv`
* Everything at once: open `notebooks/BDG2_project_colab.ipynb` in Jupyter (`jupyter notebook`) and run all cells.

`--quick` uses 100 trees, 2 CV repeats, 200 bootstrap replicates, and 2 permutation repeats, so
its numbers differ slightly from the paper. Only the full run reproduces the paper exactly
(the random seed is fixed at 42).

### Step 5 (optional): rebuild the paper PDF

With a LaTeX distribution installed (MacTeX on macOS, MiKTeX on Windows):

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or upload the `paper/` folder to Overleaf (New Project → Upload Project) and click Recompile.
The paper reads its figures from `paper/figures/`; after a new run, copy
`results/figures/*.pdf` there.

---

## 3. Run it in Google Colab

### Step 1: put the code somewhere Colab can reach

Either (recommended, and the syllabus asks for a code link anyway) push this folder to a
**GitHub repository** (see Section 4), or upload the zip file `BDG2_project_code.zip` to Colab.

### Step 2: open the notebook

1. Go to <https://colab.research.google.com> → **File → Upload notebook** → choose
   `notebooks/BDG2_project_colab.ipynb`.
   (If the code is on GitHub: **File → Open notebook → GitHub** tab, paste the repository URL.)
2. **Runtime → Change runtime type → CPU** is enough (no GPU is needed).

### Step 3: run the first cell (setup)

The first code cell has two options:

* **Option A, GitHub:** set `GITHUB_URL = "https://github.com/<your-user>/<your-repo>.git"`.
  The cell clones the repository.
* **Option B, zip upload:** leave `GITHUB_URL = ""`. The cell opens a file picker; choose
  `BDG2_project_code.zip`. The cell unzips it.

The cell then installs the requirements and changes into the project folder.

### Step 4: Runtime → Run all

The notebook downloads BDG2 (about 30 seconds in Colab), runs the full pipeline (about 30–60
minutes on a free CPU runtime, which has only 2 cores; set `QUICK = True` for a 5-minute check), and then displays every
figure and table with a short explanation of how to read it.

### Step 5: keep the outputs

The last cell zips `results/` into `results.zip` and downloads it. Colab deletes files when the
runtime disconnects, so download before closing the tab.

---

## 4. Put the code on GitHub (required "link to the code")

Easiest route, no command line: create a **public** repository at <https://github.com/new>
(for example `bdg2-building-use`, with no README), click **uploading an existing file**, drag in
everything in this folder, and click **Commit changes**. Then open the repository link in a private
browser window to check that it works without logging in.

With git installed you can instead run, in this folder:

```bash
git init && git add . && git commit -m "BDG2 cross-site building-use classification"
git branch -M main
git remote add origin https://github.com/<your-user>/bdg2-building-use.git
git push -u origin main
```

`data/raw/` is excluded by `.gitignore`; anyone who runs the code downloads the data
automatically.

---

## 5. How the study works (short version)

1. **Selection.** 1,636 buildings → 1,578 with an electricity meter → 1,559 with a use label →
   1,400 with positive readings in ≥ 80% of the 17,544 hours → 1,336 whose meter really records
   hourly values (the 52 buildings at site *Gator*, plus 2 others, store daily totals spread evenly
   over 24 hours) → **1,217 buildings at 16 sites** in the 5 classes that have ≥ 5 buildings at ≥ 5 sites.
2. **Cleaning.** DST transition hours, zero runs ≥ 24 h, identical values repeated ≥ 24 h, and
   readings > 10 × the building median become missing; gaps ≤ 3 h are interpolated.
3. **Features.** Each series is divided by its own mean, then summarised by 50 shape features:
   the 24-hour weekday profile, the 12-month profile, and 14 ratios/statistics (night/day,
   weekend/weekday, load factor, peak hour, 24 h and 168 h autocorrelation, summer/winter,
   winter-holiday ratio, variability, ramps). No identifier or metadata is ever a feature.
4. **Models.** Majority baseline, logistic regression, depth-4 decision tree, random forest;
   class-balanced weights; fixed hyperparameters in the main analysis; preprocessing fit inside each training fold.
5. **Validation.** (a) stratified 5-fold random CV repeated 5 times versus (b) leave-one-site-out.
   Macro-F1 is the primary metric; 95% confidence intervals come from a site-level bootstrap
   (2,000 replicates), which also gives a paired interval for the random − LOSO gap.
6. **Interpretation.** Per-class and per-site results, confusion matrices, LOSO permutation
   importance (single features and feature groups), logistic-regression coefficients, decision-tree rules.
7. **Nested cross-validation.** The same comparison with hyperparameters tuned by grid search
   inside each outer fold (inner GroupKFold over training sites for LOSO, stratified 5-fold for random CV).
8. **Extra analyses.** k-means clustering of weekday profiles; site identifiability; coverage-threshold
   sensitivity (50/80/90%); site-wise feature standardisation; performance vs. number of training sites.

---

### Rebuilding the slides (optional)

The deck is generated from `results/` so its numbers always match the paper. With Node.js installed:

```bash
npm install pptxgenjs
node presentation/build_deck.js
```

You can also simply edit the `.pptx` in PowerPoint, Keynote, or Google Slides.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `RuntimeError: ... has SHA-256 ..., expected ...` | The download was cut off or saved a Git LFS pointer. Delete `data/raw/electricity.csv` and run again. |
| Download blocked (company/university network) | Download the two files by hand from <https://github.com/buds-lab/building-data-genome-project-2> (`data/metadata/metadata.csv`, `data/meters/raw/electricity.csv`, click "Download raw file") and put them in `data/raw/`. |
| `ModuleNotFoundError: bdg2_usecls` | Run the command from the project folder (the one containing `run_pipeline.py`). |
| Run is slow | Use `--quick`, or lower `RF_N_ESTIMATORS` in `bdg2_usecls/config.py`. |
| Colab disconnected mid-run | Re-run the setup cell, then Run all again (the data download is quick). |

---

## 7. Data, license, and AI-use statement

* Data: C. Miller et al., "The Building Data Genome Project 2," *Scientific Data* 7, 368 (2020),
  <https://github.com/buds-lab/building-data-genome-project-2> (CC BY 4.0 / MIT).
* AI use (required by the course policy): Claude (Anthropic) assisted with the feasibility
  analysis, code drafting, debugging, and editing of the proposal, paper, and slides. All results
  come from running this code on the official data; the author reviewed the code and the text and
  can explain every step.
