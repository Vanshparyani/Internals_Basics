"""
Task 2 — CLI Predictor (used inside Docker container)
Usage:
  python predict_cli.py --constituency_population 300034 \
                        --candidates_count 8 \
                        --literacy_rate 77.6 \
                        --is_urban 1
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}", file=sys.stderr)
        sys.exit(1)
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="BallotCast voter turnout predictor")
    parser.add_argument("--constituency_population", type=float, required=True)
    parser.add_argument("--candidates_count", type=float, required=True)
    parser.add_argument("--literacy_rate", type=float, required=True)
    parser.add_argument("--is_urban", type=int, required=True, choices=[0, 1])
    return parser.parse_args()


def main():
    args = parse_args()

    features = np.array(
        [[args.constituency_population, args.candidates_count,
          args.literacy_rate, args.is_urban]]
    )

    model = load_model()
    prediction = float(model.predict(features)[0])
    prediction = round(prediction, 4)

    result = {
        "image_name": "ballotcast-predictor",
        "image_tag": "v1",
        "base_image": "python:3.12-slim",
        "test_input": {
            "constituency_population": args.constituency_population,
            "candidates_count": args.candidates_count,
            "literacy_rate": args.literacy_rate,
            "is_urban": args.is_urban,
        },
        "prediction": prediction,
    }

    print(json.dumps(result, indent=2))

    # Also save results/step2_s3.json if results dir exists
    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_path = os.path.join(RESULTS_DIR, "step2_s3.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
