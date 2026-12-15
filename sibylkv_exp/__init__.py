"""Experiment tooling for the SibylKV overlap study (config, workloads, sweep runner, analysis).

Deliberately stdlib-only (matplotlib is imported lazily for plots) so it imports and tests
on a machine without torch / a GPU. It lives outside `sibylkv/` because that package's
__init__ imports torch.
"""
