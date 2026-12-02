# Module 1 Specification: Interactive Lactate Step-Test Uncertainty Explorer

## Target File Tree
```text
├── GEMINI.md
├── requirements.txt
├── docs/
│   └── SPEC_MODULE_1_LACTATE.md
├── core/
│   ├── __init__.py
│   ├── generator.py      # True athlete curve (with initial dip), protocol & noise models
│   ├── lt1.py            # LT1 detection criteria & Monte Carlo stability
│   ├── fitting.py        # ODR/WLS piecewise linear fits, covariance propagation, auto-cut, Monte Carlo
│   └── plotting.py       # Interactive Plotly + publication-grade Matplotlib exporters
├── app.py                # 5-stage Streamlit teaching application
├── notebooks/
│   └── lactate_figures.ipynb  # Reproducible notebook for slide figure generation
└── tests/
    └── test_math.py      # Mathematical & statistical verification suite
