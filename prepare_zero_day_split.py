"""Prepare a leakage-audited single-group holdout split for OSNN-X evaluation."""
import argparse, json
from evaluation.zero_day import create_group_holdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--group-field", required=True,
                        choices=("attack_family", "language", "source_id", "campaign_id",
                                 "encoding_type", "modality_combo", "timestamp_group"))
    parser.add_argument("--holdout-value", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(create_group_holdout(args.input, args.output_dir, args.group_field,
                                          args.holdout_value), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
