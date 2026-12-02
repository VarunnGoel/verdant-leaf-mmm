Verdant Leaf MMM assignment: submission contents
=================================================

1. Verdant_Leaf_MMM_Report.pdf  (6 pages, A4)
   The report: founder summary, data audit, critique of the agency model,
   the rebuilt model and its validation, channel results, the Rs 16 Cr
   Q1 2026 recommendation, risks and next steps, and how AI was used.

2. Verdant_Leaf_MMM_Code.zip
   The complete, self-contained code package (folder Verdant_Leaf_MMM_Code/):
     run_analysis.py       - runs the whole analysis and writes outputs/
     create_report.py      - builds the PDF from those outputs
     qa_checks.py          - 63 consistency checks (data, budget, leakage, pacing, PDF vs tables)
     analysis/             - data, features, models, validation, budget, charts
     input/original/       - the supplied files, unchanged (incl. baseline_mmm.py)
     outputs/              - tables, diagnostics, charts and results.json as submitted
     requirements.txt      - pinned dependencies (Python 3.12)
     README.md             - what each file does and the method in brief
     AI_DECISION_LOG.md    - where initial approaches were changed after checking evidence
     CANDIDATE_REVIEW_AND_CONTRIBUTIONS.md
                           - my review of the first AI-generated version: five
                             observations, how each was verified, what changed

To reproduce (from inside the unzipped Verdant_Leaf_MMM_Code folder):

    python -m venv .venv
    source .venv/bin/activate        (Windows: .venv\Scripts\activate)
    pip install -r requirements.txt
    python run_analysis.py
    python create_report.py
    python qa_checks.py

The report is written to submission/Verdant_Leaf_MMM_Report.pdf inside that folder.
All paths are relative; the run takes about 15 seconds and uses a fixed seed.

Revision note: this version corrects the Meta experiment check (the replay now
uses a model fitted on 2023-24 only and mirrors the test's dark-region design),
removes the blended Meta estimate, labels the bootstrap measure as conditional,
and discloses weekly pacing and the average-quarter horizon of the uplift. The
recommended Rs 16 Cr split is unchanged.
