"""Old name of test_missing_tpf_and_secondary_not_evaluated.py, kept as an alias (V93-W0-3, see tests/INDEX.md)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)  # bare module imports, as under unittest discover -s tests

from test_missing_tpf_and_secondary_not_evaluated import *  # noqa: E402,F401,F403  keeps tests.test_s3_11_missing.<TestClass> names loadable
from _old_name_alias import load_tests_for  # noqa: E402

load_tests = load_tests_for('test_missing_tpf_and_secondary_not_evaluated')
