"""
Top-level execution script for the FearFlow Zebrafish Alarm Contagion ABM (v2).
Usage:
    python3 run.py            # Re-plot figures from cached results (or run if missing)
    python3 run.py --rerun    # Re-run full simulation campaign, validation, and figures
"""

from zebrafish_alarm_abm.run_experiments import main

if __name__ == "__main__":
    main()
