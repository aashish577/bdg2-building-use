"""Builds BDG2_project_colab.ipynb (kept as a script so the notebook is reproducible)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Cross-Site Classification of Building Use from Electricity Load Shapes
**Aashish Acharya · CSC 6740 Data Mining · Fall 2026**

This notebook reproduces the whole project in Google Colab or local Jupyter:

1. set up the code and packages,
2. download the Building Data Genome Project 2 (BDG2) data and run the pipeline,
3. walk through every stage of the data-mining process with the resulting figures and tables.

All numbers shown come from running the code; nothing is typed in by hand.
""")

md("""
## 0. Setup
**Option A (GitHub):** put your repository URL in `GITHUB_URL`.
**Option B (zip):** leave `GITHUB_URL` empty; a file picker asks for `BDG2_project_code.zip`.
Running locally in Jupyter from the `notebooks/` folder needs neither; the cell detects it.
""")
code(r'''
import os, sys, subprocess, zipfile
from pathlib import Path

GITHUB_URL = ""          # e.g. "https://github.com/<your-user>/bdg2-building-use.git"
QUICK = False            # True = 5-minute smoke test with fewer trees/repeats

IN_COLAB = "google.colab" in sys.modules
if Path("../run_pipeline.py").exists():                 # local Jupyter in notebooks/
    PROJECT = Path("..").resolve()
elif Path("run_pipeline.py").exists():
    PROJECT = Path(".").resolve()
elif GITHUB_URL:
    subprocess.run(["git", "clone", "-q", GITHUB_URL, "project"], check=True)
    PROJECT = Path("project").resolve()
else:
    from google.colab import files
    uploaded = files.upload()                            # choose BDG2_project_code.zip
    zip_name = next(iter(uploaded))
    with zipfile.ZipFile(zip_name) as archive:
        archive.extractall(".")
    PROJECT = next(p.parent for p in Path(".").rglob("run_pipeline.py")).resolve()

os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("Project folder:", PROJECT)
''')

md("""
## 1. Run the full pipeline
Downloads `metadata.csv` and raw `electricity.csv` from the official BDG2 repository (checksum
verified), then runs all ten stages (the last is nested cross-validation). Full run: about 45-75 minutes on a free
Colab CPU. If you only want to redo nested CV, run `python run_nested_cv.py` (about 15 minutes).
""")
code(r'''
cmd = [sys.executable, "run_pipeline.py"] + (["--quick"] if QUICK else [])
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
    for line in proc.stdout:
        print(line, end="")
assert proc.returncode == 0, "pipeline failed - see the log above"
''')

code(r'''
import json
import pandas as pd
from IPython.display import Image, display, Markdown

pd.set_option("display.precision", 3)
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
metrics = json.loads((PROJECT / "results" / "metrics.json").read_text())
table = lambda name, **kw: pd.read_csv(TABLES / f"{name}.csv", **kw)
show = lambda name, width=850: display(Image(filename=str(FIGURES / f"{name}.png"), width=width))
''')

md("""
## 2. Data understanding
BDG2 contains hourly meter readings for 2016-2017 from 1,636 non-residential buildings at 19 sites.
We use the raw electricity file (17,544 hours x 1,578 buildings) and the metadata label
`primaryspaceusage`.
""")
code(r'''
display(pd.Series(metrics["raw"], name="value").to_frame())
''')

md("""
### Selection funnel
Each step is a documented rule. The *real hourly resolution* step was added after exploration:
every building at site Gator (and two others) stores a daily total spread evenly over 24 hours, so
its "hourly" profile is flat and would teach the model a site artefact.
""")
code(r'''
display(table("selection_funnel"))
display(table("class_table", index_col=0))
''')

md("""
### Class composition by site
Classes are spread unevenly: Rat holds most Public-services buildings. This matters for
leave-one-site-out evaluation, because when Rat is held out the model has seen few Public-services
examples.
""")
code('show("fig01_class_by_site")')

md("""
## 3. Data quality and cleaning
Suspicious readings become missing values (never invented values). The audit counts how many
building-hours each rule touched.
""")
code(r'''
display(table("cleaning_audit", index_col=0))
show("fig02_cleaning_example")
''')

md("""
## 4. Exploratory analysis
Profiles are divided by each building's mean so that size does not matter, only shape.
Education and office buildings have a strong weekday daytime peak and a weak weekend; lodging
(mostly dormitories) peaks in the evening and looks similar on weekends; entertainment peaks later
in the day.
""")
code(r'''
show("fig03_class_profiles")
show("fig04_monthly_profiles", 450)
''')

md("""
### PCA of the 50 features
Each panel highlights one class against all others in grey. Classes overlap heavily in two
dimensions, so we expect moderate, not perfect, classification.
""")
code(r'''
show("fig05_pca")
print("Variance explained by PC1, PC2:", metrics["pca_explained_variance_first2"])
''')

md("""
### Can load shape reveal the *site*?
If features identify the site, a random split lets the model exploit site-specific habits, which is
exactly why random CV can be optimistic.
""")
code('print(metrics["site_identifiability"])')

md("""
## 5. Classification: random CV vs. leave-one-site-out
Macro-F1 averages the F1 of the five classes, so every class counts equally. Confidence intervals
resample whole sites (cluster bootstrap), because buildings at one site are not independent.
""")
code(r'''
display(table("main_results", index_col=[0, 1]))
show("fig06_scheme_comparison", 450)
display(table("gap_random_minus_loso", index_col=0))
show("fig13_gap_bootstrap", 450)
''')

md("## 6. Which classes and which sites transfer?")
code(r'''
display(table("per_class_random_forest", header=[0, 1], index_col=0))
show("fig08_per_class_f1", 450)
show("fig07_confusion_rf")
print(metrics["public_services_dominant_site"])
display(table("per_site_rf", index_col=0))
show("fig09_per_site_accuracy", 450)
''')

md("""
## 7. Interpretation
Permutation importance is measured on held-out sites, so it shows what *transfers*. Correlated
features (e.g., the 24 hourly values) are also shuffled as groups.
""")
code(r'''
show("fig10_permutation_importance")
display(table("permutation_importance_groups", index_col=0))
print(json.dumps(metrics["logistic_top_positive_coefficients"], indent=1))
print((TABLES / "decision_tree_rules.txt").read_text())
show("fig11_decision_tree", 1000)
''')

md("""
## 8. Clustering (unsupervised)
Do natural groups of weekday profiles correspond to building use? Adjusted Rand index (ARI) near 0
means no agreement beyond chance; 1 means identical partitions.
""")
code(r'''
print(metrics["clustering"])
show("fig12_clustering")
''')

md("## 9. Robustness checks")
code(r'''
display(table("sensitivity_coverage"))
display(table("site_standardisation", index_col=0))
show("fig14_site_count_curve", 450)
''')

md("""
## 10. Nested cross-validation (hyperparameter tuning)
Each outer fold tunes the model in an inner loop that never sees the outer test data.
Nested LOSO: outer = one held-out site, inner = GroupKFold over the other sites.
Nested random CV: outer and inner are ordinary stratified 5-fold splits.
If tuning were the reason for the gap, the nested LOSO bars would close it; they do not.
""")
code(r'''
display(table("nested_cv_results", index_col=0))
show("fig15_nested_cv", 450)
display(table("nested_cv_selected_params").head(20))
''')

md("## 11. Save the results")
code(r'''
import shutil
shutil.make_archive("results", "zip", PROJECT / "results")
if IN_COLAB:
    from google.colab import files
    files.download("results.zip")
print("results.zip written")
''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
})
nbf.write(notebook, Path(__file__).with_name("BDG2_project_colab.ipynb"))
print("notebook written")
