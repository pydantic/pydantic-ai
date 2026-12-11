from scripts.list_over_budget_tests import over_budget


def test_over_budget_keeps_parameter_ids_with_spaces_distinct():
    log = """\
============================== slowest durations ===============================
1.00s setup    tests/test_modes.py::test_mode[read only]
9.00s call     tests/test_modes.py::test_mode[read only]
2.00s setup    tests/test_modes.py::test_mode[read write]
6.00s call     tests/test_modes.py::test_mode[read write]
9.00s teardown tests/test_modes.py::test_mode[read write]
"""
    assert over_budget(log, budget=8) == {'tests/test_modes.py::test_mode[read only]': (1.0, 9.0)}
