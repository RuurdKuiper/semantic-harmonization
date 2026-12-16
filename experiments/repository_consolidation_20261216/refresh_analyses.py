"""Refresh useful exploratory artefacts from completed 0.70 outputs; no inference."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 from experiments.reference_size_performance_20261215 import run as size
 size.VALIDATION=ROOT/'results/experiments/corrected_threshold_20261215/final_metrics.csv'
 size.TEST=ROOT/'results/experiments/corrected_threshold_20261215/test_metrics.csv'
 size.OUT=ROOT/'artifacts/reference_size_performance_20261216'
 size.main()
 p=size.OUT/'README.md';p.write_text(p.read_text()+'\nCurrent primary results: review confidence below 0.70, unchanged 300-code cap. This replaces the archived 0.30-threshold plot.\n')
 from experiments.required_only_sensitivity_20261215 import run as scoring
 scoring.SOURCE=ROOT/'results/experiments/corrected_threshold_20261215'
 scoring.OUT=ROOT/'artifacts/required_only_sensitivity_20261216'
 scoring.main()
 for p in list(scoring.OUT.glob('figure8_*')):p.rename(p.with_name(p.name.replace('figure8_','benchmark_',1)))
 p=scoring.OUT/'README.md';s=p.read_text().replace('figure8_','benchmark_').replace('The existing Figure 8 comparator','The primary benchmark comparator').replace('alternative Figure 8','alternative benchmark plot')
 s=s.replace('Reproduce: .venv-study/bin/python experiments/required_only_sensitivity_20261215/run.py','Reproduce both current exploratory analyses: .venv-study/bin/python -m experiments.repository_consolidation_20261216.refresh_analyses')
 p.write_text(s+'\nCurrent primary outputs use review confidence below 0.70 and the unchanged 300-code cap. This replaces the archived 0.30-threshold sensitivity analysis. These plots remain exploratory and are not manuscript figures.\n')
if __name__=='__main__':main()
