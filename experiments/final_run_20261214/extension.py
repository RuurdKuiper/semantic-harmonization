"""Repeat the manuscript's embedding comparison with the newly frozen remote models."""
import yaml
from dotenv import load_dotenv

from experiments.final_run_20261214.prepare import ROOT, OUT, immutable_text
from experiments.final_run_20261214.run import (
    FinalStudy, module, load_reference, metrics, encoder, install_audit, lock_models,
)
from experiments.pipeline_design.parallel_benchmark import locked


def main():
    load_dotenv(ROOT/'.env')
    lock_models()
    module.Study = FinalStudy
    module.create_embedding_model = encoder
    module.load_aesi_dataset = load_reference
    module.confusion_metrics = metrics
    install_audit()
    # Import after installing adapters: Comparison then binds the same audited
    # Study, reference loader and scoring functions as the primary refresh.
    from experiments.pipeline_design.embedding_comparison import Comparison
    # The inherited report refreshes BOTH historical manuscript audits when
    # complete. Keep the report/figures but suppress that publication side
    # effect until all refreshed numerical sections can be adopted together.
    import experiments.pipeline_design.result_audit as audit_module
    audit_module.refresh = lambda *args, **kwargs: None
    cfg = yaml.safe_load((ROOT/'experiments/pipeline_design/embedding_comparison.yaml').read_text())
    cfg.update(source_study_config=str((OUT/'study.yaml').relative_to(ROOT)),
               output_dir=str((OUT/'embedding_comparison').relative_to(ROOT)))
    immutable_text(OUT/'embedding_comparison.yaml', yaml.safe_dump(cfg, sort_keys=False))
    with locked(OUT/'worker.lock', blocking=False):
        comparison = Comparison(cfg)
        # This source corpus is already complete and verified by Comparison's
        # embedding-cache checks; build_cache reuses it without paid rebuilding.
        comparison.run()


if __name__ == '__main__':
    main()
