# CLEM-CE Supplementary Materials

Supplementary reproducibility package for the conference submission:

**CLEM-CE: A Governed Co-Learning Ecosystem for AI Agents in Continuing Education**

## Contents

```text
simulation/
  Supplementary_File_1_CLEM_CE_simulation_code.py
      Deterministic simulation and table builder.
  Supplementary_File_2_CLEM_CE_outcomes_for_manuscript.csv
      Manuscript outcome table (Table 4).
  Supplementary_File_3_CLEM_CE_simulation_summary.csv
      Raw and scaled mean/SEM summaries for all metrics.
  Supplementary_File_4_CLEM_CE_simulation_replications.csv
      Stored replication-level data (100 replications x 3 conditions).
figures/
  Figure_3_Comparative_simulation_outcomes_300dpi.png
      300 dpi comparative-outcomes chart used as Fig. 3.
```

## Reproducing the manuscript table

Use Python 3 with `numpy` and `pandas` installed.

```bash
pip install -r requirements.txt
cd simulation
python Supplementary_File_1_CLEM_CE_simulation_code.py
```

By default, the script rebuilds Files 2 and 3 from the stored replication-level data in File 4, so the manuscript Table 4 values regenerate exactly.

To regenerate the replication data from scratch, run:

```bash
python Supplementary_File_1_CLEM_CE_simulation_code.py --rerun
```

The simulation uses fixed seeds. A fresh deterministic rerun yields statistically equivalent results and preserves the same rounded manuscript-level conclusions.

## Reporting rescalings

Two raw model quantities are reported on a common 0-1 index scale in Table 4. Both are fixed, monotone affine rescalings applied for presentation only and do not change the ranking of conditions:

```text
recommendation alignment index = 0.55 * recommendation_accuracy + 0.43
overreliance risk index        = 50   * overreliance_risk_raw
```

The raw, unrescaled values are available in `Supplementary_File_3_CLEM_CE_simulation_summary.csv`.

## Data note

This package contains simulated data only. No human-participant data, learner records, credentials, or institutional private data are included.

## Suggested repository description

> Supplementary simulation code, replication data, and figure for the CLEM-CE conference submission.

## Suggested citation

Islam, M. M., Khan, S. A. M. M. H., & Lamagna, D. C. Z. CLEM-CE: A Governed Co-Learning Ecosystem for AI Agents in Continuing Education. Conference submission.
