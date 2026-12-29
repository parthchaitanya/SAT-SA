# SAT-SA: Supervisory Analytics Tool for SOC Assessment

A proof of concept that reviews how Security Operations Center (SOC) analysts handled past cases. It flags weak case handling and missing data, ranks analysts and organizations by review priority, and explains each result in plain language using a local LLM.

**Tech stack:** Python · Streamlit · Pandas · NumPy · Pydantic · Ollama (Llama 3.2) · YAML · Faker

Built for Smart India Hackathon problem statement SIH26157. This is a student prototype using synthetic data. It is not an official NCIIPC or NTRO product.

## Why

Supervisors cannot read every closed SOC case. Some problems are visible in the record, such as a critical alert closed without escalation. Others only show up as something *missing*, such as an organization that stops reporting a type of alert. SAT-SA looks for both.

- **Positive space gaps:** mistakes visible in a case record
- **Negative space gaps:** expected activity or evidence that is absent

## Features

- **Eight detection rules** with evidence attached to every finding
- **Peer benchmarking** using z-scores and interquartile range (IQR) fences
- **Risk scores from 0 to 100** for analysts and organizations, with weights set in YAML
- **Local LLM briefings** through Ollama, with a rule-based fallback when it is not running
- **Five-tab Streamlit dashboard** covering overview, both gap types, drill-down and export
- **Exports** in Markdown, CSV and JSON

## How it works

```mermaid
flowchart LR
    A[Synthetic SOC cases] --> B[Positive gap engine<br/>4 rules]
    A --> C[Negative gap engine<br/>4 rules]
    P[Peer benchmarking] --> C
    B --> D[Risk scoring<br/>0 to 100]
    C --> D
    D --> E[Streamlit dashboard]
    E --> F{Ollama running?}
    F -->|Yes| G[Llama 3.2 briefing]
    F -->|No| H[Rule-based briefing]
```

## Detection rules

| ID | Rule | Triggers when |
|---|---|---|
| POS_01 | Minimal notes | Notes have fewer than 6 words or 25 characters, or only a trivial keyword |
| POS_02 | Unescalated alert | A high or critical alert is closed without escalation |
| POS_03 | Repeated notes | An analyst uses the same note text in two or more cases |
| POS_04 | Rushed closure | A case closes faster than the minimum for its severity (2 to 15 minutes) |
| NEG_01 | Telemetry blindspot | An organization has few or no alerts of a type its peers report |
| NEG_02 | Low case volume | An analyst's z-score is -1.4 or lower, or volume is below the IQR fence |
| NEG_03 | Silence window | Alerts in a 10-day window fall to 20% or less of the organization's average |
| NEG_04 | Missing evidence | At least 30% of an analyst's cases, or twice the group rate, lack complete evidence |

## Risk scoring

| Analyst factor | Weight | Organization factor | Weight |
|---|---|---|---|
| Cases with positive gaps | 35% | Telemetry blindspots | 40% |
| Negative gap impact | 25% | Silence windows | 30% |
| Unescalated high or critical cases | 20% | Cases with positive gaps | 20% |
| Missing evidence | 10% | Missing evidence | 10% |
| Low-volume penalty | 10% | | |

Scores are meant to help a supervisor decide what to review first. They are not a verdict on an analyst's performance.

## Sample results

Output of `python test_pipeline.py` on the default dataset (140 cases, seed 42):

| Measure | Result |
|---|---|
| Cases, organizations, analysts | 140, 10, 7 |
| Positive gap findings | 62 |
| Negative gap findings | 31 |
| Highest-ranked analysts | The 3 given planted case-handling problems |

The dataset is synthetic and was written alongside the rules, so these results show that the pipeline works, not how accurate it would be on real cases.

## Getting started

Requires Python 3.10 or later.

**1. Clone and install**

```bash
git clone https://github.com/parthchaitanya/SAT-SA.git
cd SAT-SA
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Set up the local LLM (optional)**

Install [Ollama](https://ollama.com), then run:

```bash
ollama pull llama3.2
```

**3. Run the dashboard**

```bash
streamlit run app.py
```

Open http://localhost:8501. To run the pipeline without the dashboard, use `python test_pipeline.py`.

## Project structure

```text
├── app.py                        # Streamlit dashboard
├── config/rules.yaml             # Thresholds, weights and model settings
├── core/
│   ├── schema.py                 # Pydantic models
│   ├── data_generator.py         # Synthetic case records
│   ├── positive_gap_engine.py    # POS_01 to POS_04
│   ├── negative_gap_engine.py    # NEG_01 to NEG_04
│   ├── peer_benchmarking.py      # Z-scores, IQR and peer averages
│   ├── risk_scoring.py           # Composite risk scores
│   └── explainability.py         # Ollama and fallback briefings
├── test_pipeline.py              # End-to-end pipeline run
└── requirements.txt
```

## Known limitations

- The dashboard uses generated data only. There is no upload for real case records yet.
- NEG_03 is too sensitive for small datasets: it flags all 10 organizations in the default data, although only one silence window was planted.
- NEG_01 also flags gaps caused by chance, because each organization has few cases.
- POS_03 matches identical notes only. `note_similarity_threshold` in `rules.yaml` is not used yet.
- Analysis and LLM calls run locally, but the dashboard requests fonts from Google. Remove that import for a fully offline setup.
- `test_pipeline.py` runs the pipeline and prints results. It does not contain assertions.
