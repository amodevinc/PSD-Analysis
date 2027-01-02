# Platform screen door reliability

Two sensors have worked for three years. **Which is more likely to fail in the next two?** The model estimates a 47.8% chance for an entry/exit sensor and 23.6% for an obstacle sensor.

<a href="https://amodevinc.github.io/amodevinc/rail/">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/amodevinc/PSD-Analysis/main/docs/risk-mobile.svg">
    <img src="docs/risk.svg" width="100%" alt="Estimated two-year failure risk among working components. At ages one, three and five, entry/exit sensor risk rises from 31.5% to 47.8% to 59.0%. Obstacle sensor risk rises from 14.8% to 23.6% to 30.4%.">
  </picture>
</a>

**[Explore nine components](https://amodevinc.github.io/amodevinc/rail/)** · [Inspect the estimates](survival_insights_summary.csv) · [Run the dashboard](#run-the-dashboard) · [Compare maintenance strategies](https://alainmorris.com/projects/korail-psd-research#model-heading)

I analyzed **10,078 platform screen door failure records across 279 stations** for my [KORAIL research](https://alainmorris.com/projects/korail-psd-research). This repository lets you inspect the fitted survival models, change the age of a working component and compare the estimates. The linked study covers the four maintenance strategies and Monte Carlo simulation separately.

## Explore the estimates

[Open the explorer in your browser](https://amodevinc.github.io/amodevinc/rail/). Change the component, location and age interval to see how the risk estimate changes.

[Offline HTML](docs/explorer.html) · The same example also works without a connection.

1. Leave **Start year** at 3 and **End year** at 5. Select **Obstacle Sensor** to see its survival curve and the calculation behind 23.6%.
2. Change **Start year** to 5. The next two years carry an estimated 30.4% risk for the same component type.
3. Select **Underground**. The **Obstacle Sensor** estimate draws on 85 failure records. Switch to **Entry/Exit Sensor** and the sample drops to eight. Keep that difference in mind when comparing estimates.

## Why the starting age matters

The model estimates that **33.6%** of entry/exit sensors survive five years from installation. A sensor still working at year three has already made it past the early failures. To estimate its remaining risk, divide survival at year five by survival at year three, then subtract from one.

| Component | Survival at year 3 | Survival at year 5 | Failure risk from 3 to 5, given survival to 3 |
| --- | ---: | ---: | ---: |
| Entry/exit sensor | 64.4% | 33.6% | **47.8%** |
| Obstacle sensor | 82.8% | 63.3% | **23.6%** |

The [calculation](reliability.py) uses the unrounded probabilities from the same component and location group. For the entry/exit sensor, `1 − 0.3358 / 0.6437 ≈ 47.8%`. The source publishes estimates at years 1, 2, 3, 5, 7 and 10. The explorer offers all 15 intervals between them.

## What the data can tell us

- **Counts and exposure.** The nine Overall groups total 10,078 failure records. Of those, 8,341 are above ground, 1,734 underground and 3 lack a location. Adding those subsets to Overall counts the same records twice. These counts cannot tell us how many doors were at risk at each age.
- **Model assumptions.** The [Weibull accelerated failure time models](component_regression_params.json) associate more daily train runs with longer time to failure for all nine components. Station age or maintenance frequency could help explain the association. The coefficients alone cannot establish cause.
- **Uncertainty.** The summary has no confidence intervals. The estimates describe groups and cannot establish when to replace an individual part. The dashboard uses saved model parameters. Reproducing the original model fitting would require the training procedure and censoring assumptions.

## Run the dashboard

The [Streamlit app](failure_dashboard.py) supports English and Korean. **Risk by age** starts with the two sensors above. The other tabs show cumulative failure curves, median time to failure and a custom estimate for a chosen location and daily train count.

```bash
git clone https://github.com/amodevinc/PSD-Analysis.git
cd PSD-Analysis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run failure_dashboard.py
```

Python 3.11 was used for verification. The dashboard reads `survival_insights_summary.csv` and `component_regression_params.json` from the project root. The optional `psd_failures_cleaned_filtered.csv` enables station lookup and Korean component names. Without it, the interface still switches languages and uses English names for the components.

## Verify the results

```bash
python build_explorer.py
python -m unittest discover -s tests
```

[Model tests](tests/test_reliability.py) compare 405 estimates with the source probabilities, check the group totals and reject invalid intervals. [Dashboard tests](tests/test_dashboard.py) exercise both languages, prediction and station lookup using a fictional station. The figure check and model tests use the Python standard library. The dashboard tests require the app dependencies.

After an intentional change to the source estimates, run `python build_explorer.py --write` to refresh the figures and embedded data. Check the featured numbers in this README before publishing.
