"""Contract suites for components (`hsmmkit.testing`, public API, semver-stable from 0.3.0).

`family_contract` (emission families), `duration_contract`, `metric_contract`, `source_contract` and
`clock_contract`. A plug-in registers a case and imports the suite's `pytest_generate_tests` and
`test_*_contract` into its test module (see `docs/guide/extending/plugins.md`).
"""
