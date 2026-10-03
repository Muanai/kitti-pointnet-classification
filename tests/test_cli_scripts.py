import os
import subprocess
import sys


def test_scripts_syntax_and_importability():
    # Verify scripts are valid python files that compile without syntax error
    for script_name in ["run_experiment.py", "evaluate.py", "prepare_dataset.py"]:
        script_path = os.path.join("scripts", script_name)
        assert os.path.exists(script_path)
        with open(script_path, "r", encoding="utf-8") as f:
            code = f.read()
            compile(code, script_path, "exec")
