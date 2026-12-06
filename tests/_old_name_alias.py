"""Support for the old ID-named test modules kept as aliases of their behaviour-named modules (V93-W0-3, INDEX.md)."""
import fnmatch
import importlib


def load_tests_for(real_name):
    """unittest load_tests for an alias module.

    Under discover the real module matches the pattern itself and is collected there, so the alias adds no tests
    (no duplicates). Loaded by name (python -m unittest tests.<old>, or discover -p <old>.py) it runs the real tests.
    """
    def load_tests(loader, tests, pattern):
        if pattern is not None and fnmatch.fnmatch(real_name + '.py', pattern):
            return loader.suiteClass()
        return loader.loadTestsFromModule(importlib.import_module(real_name))
    return load_tests
