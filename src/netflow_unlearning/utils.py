"""Small console helpers."""

from datetime import datetime


def log_step(step_num: int, step_name: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n\033[36m[{timestamp}]\033[96m [Step {step_num}]\033[0m {step_name}")
