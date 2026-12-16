# All review experiments paused

Last active local batch completed and saved: 608 / 2,004 additional decisions. The queued correction worker and automatic publisher are also paused. Completed proprietary results are retained.

Resume only when the user requests it, from the repository root:

```sh
.venv-study/bin/python -m experiments.review_extension_20261215.run --launch --branch local
.venv-study/bin/python -m experiments.corrected_threshold_20261215.run --launch --branch local
.venv-study/bin/python -m experiments.corrected_threshold_20261215.publish --launch
```

The original local extension starts first; the queued local correction run shares its GPU lock. The publisher waits for completion of both. Existing checkpoints are validated and reused.
