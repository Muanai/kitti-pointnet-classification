import os
import unittest
import sys


class TestCliScripts(unittest.TestCase):

    def test_scripts_syntax_and_importability(self):
        # Verify scripts are valid python files that compile without syntax error
        for script_name in ["run_experiment.py", "evaluate.py", "prepare_dataset.py"]:
            script_path = os.path.join("scripts", script_name)
            self.assertTrue(os.path.exists(script_path))
            with open(script_path, "r", encoding="utf-8") as f:
                code = f.read()
                compile(code, script_path, "exec")


if __name__ == "__main__":
    unittest.main()
