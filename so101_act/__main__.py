import argparse
import json
from .dataset import inspect_dataset


def main():
    parser = argparse.ArgumentParser(description="Inspect local SO-101 datasets offline")
    parser.add_argument("dataset", help="LeRobot ZIP")
    args = parser.parse_args()
    print(json.dumps(inspect_dataset(args.dataset), indent=2))


if __name__ == "__main__":
    main()
