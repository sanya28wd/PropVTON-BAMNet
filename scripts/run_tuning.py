"""
Loss-weight tuning (Stage 1.5): train and evaluate runs 2-7, one after another.

How to run (all 6 runs, about 4 hours each on the Mac):
    caffeinate -i python scripts/run_tuning.py

Only some runs (e.g. split the work between the Mac and the RTX laptop):
    python scripts/run_tuning.py --runs 2 3 4      # on one machine
    python scripts/run_tuning.py --runs 5 6 7      # on the other

Just print the results table (no training):
    python scripts/run_tuning.py --summary

Each run = train.py (20 epochs) + scripts/evaluate_bamnet.py.
A run that already has outputs/eval/<run-name>/results.json is skipped,
so if the Mac restarts you can start the same command again and it continues
with the next unfinished run.
"""

import argparse
import json
import os
import subprocess
import sys


# run number: (lambda_boundary, lambda_leak, question it answers)
RUNS = {
    1: (1.0, 1.0, "main run (already done)"),
    2: (0.0, 1.0, "no boundary loss"),
    3: (1.0, 0.0, "no leak loss"),
    4: (0.0, 0.0, "plain BCE + Dice only"),
    5: (2.0, 1.0, "stronger boundary loss"),
    6: (1.0, 2.0, "stronger leak loss"),
    7: (0.5, 0.5, "weaker extra losses"),
}


def run_name(number):
    """Run 1 is called bamnet_v1; the others e.g. bamnet_r2_b0.0_l1.0"""
    if number == 1:
        return "bamnet_v1"
    lambda_boundary, lambda_leak, _ = RUNS[number]
    return "bamnet_r" + str(number) + "_b" + str(lambda_boundary) + "_l" + str(lambda_leak)


def results_file(number):
    return os.path.join("outputs", "eval", run_name(number), "results.json")


def train_and_evaluate(number, num_workers):
    lambda_boundary, lambda_leak, question = RUNS[number]
    name = run_name(number)
    print()
    print("=" * 60)
    print("Run", number, "-", question, "| lambda_boundary =", lambda_boundary, "| lambda_leak =", lambda_leak)
    print("=" * 60)

    os.makedirs("logs", exist_ok=True)
    log_file = os.path.join("logs", name + "_output.txt")

    # 1. Train (output goes to the screen AND to the log file)
    # "-u" = print lines straight away instead of saving them up
    train_command = [sys.executable, "-u", "train.py",
                     "--run-name", name,
                     "--lambda-boundary", str(lambda_boundary),
                     "--lambda-leak", str(lambda_leak),
                     "--num-workers", str(num_workers)]
    with open(log_file, "w") as log:
        process = subprocess.Popen(train_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        process.wait()
    if process.returncode != 0:
        print("Training of run", number, "FAILED. See", log_file)
        return False

    # 2. Evaluate (M0 baseline, boundary F, garment swap, pictures)
    eval_command = [sys.executable, "scripts/evaluate_bamnet.py", "--run-name", name,
                    "--num-workers", str(num_workers)]
    if subprocess.run(eval_command).returncode != 0:
        print("Evaluation of run", number, "FAILED.")
        return False
    return True


def print_summary():
    print()
    print("Loss-weight tuning results (val set). Pick: highest boundary F + Dice, leak breaks ties.")
    print("run  lambda_b  lambda_l  dice    iou     boundary_f  leak    area   swap_grew%  question")
    for number in RUNS:
        lambda_boundary, lambda_leak, question = RUNS[number]
        if not os.path.exists(results_file(number)):
            print(str(number).ljust(5) + str(lambda_boundary).ljust(10) + str(lambda_leak).ljust(10)
                  + "(not run yet)".ljust(62) + question)
            continue

        with open(results_file(number)) as f:
            results = json.load(f)
        scores = results["bamnet"]
        swap = results["garment_swap"]
        swap_grew = "-" if swap is None else str(round(swap["percent_mask_grew"], 1))
        print(str(number).ljust(5)
              + str(lambda_boundary).ljust(10)
              + str(lambda_leak).ljust(10)
              + str(round(scores["dice"], 4)).ljust(8)
              + str(round(scores["iou"], 4)).ljust(8)
              + str(round(scores["boundary_f"], 4)).ljust(12)
              + str(round(scores["leak"], 4)).ljust(8)
              + str(round(scores["area_ratio"], 3)).ljust(7)
              + swap_grew.ljust(12)
              + question)


def main():
    parser = argparse.ArgumentParser(description="Run the loss-weight tuning runs 2-7")
    parser.add_argument("--runs", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7], help="which runs to do")
    parser.add_argument("--summary", action="store_true", help="only print the results table")
    parser.add_argument("--num-workers", type=int, default=4, help="CPU processes for data loading (use 7 on an 8-CPU cloud VM)")
    args = parser.parse_args()

    if not args.summary:
        for number in args.runs:
            if number not in RUNS or number == 1:
                print("Skipping run", number, "(must be one of 2-7)")
                continue
            if os.path.exists(results_file(number)):
                print("Run", number, "already done, skipping.")
                continue
            train_and_evaluate(number, args.num_workers)

    print_summary()


if __name__ == "__main__":
    main()
