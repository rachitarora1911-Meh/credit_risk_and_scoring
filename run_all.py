"""Run the whole project end-to-end."""

import subprocess
import sys

for step in ["data.py", "model.py", "score.py", "portfolio_risk.py"]:
    print(f"\n{'=' * 50}\nRUN {step}\n{'=' * 50}")
    if subprocess.run([sys.executable, step]).returncode != 0:
        sys.exit(f"Failed: {step}")
print("\nDone.")
