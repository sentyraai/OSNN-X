"""Stream JSONL text into versioned pretrained-token fields for OSNN-X v4.

Input rows must contain a string `text` field plus the normal OSNN `input_ids`
(and labels). This script never downloads custom model code; model/tokenizer files
must already be staged locally unless --allow-download is explicitly supplied.
"""
from __future__ import annotations
import argparse, json, os, tempfile
from pathlib import Path
from osnn.backbones.tokenization import load_tokenizer
from osnn.backbones.base import tokenizer_identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--prefix", default="query: ")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args(argv)
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    tokenizer = load_tokenizer(args.model, args.revision, local_files_only=not args.allow_download)
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer must define a pad token")
    identity = tokenizer_identity(tokenizer, args.model, args.revision).to_dict()
    source, destination = Path(args.input), Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out, source.open("r", encoding="utf-8") as inp:
            for line_no, line in enumerate(inp, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"line {line_no}: each row requires a string `text` field")
                encoded = tokenizer(args.prefix + row["text"], add_special_tokens=True,
                                    truncation=True, max_length=args.max_length,
                                    padding=False, return_attention_mask=False)
                ids = encoded.get("input_ids", [])
                if not ids:
                    raise ValueError(f"line {line_no}: tokenizer returned empty input")
                row["pretrained_input_ids"] = list(map(int, ids))
                row["pretrained_tokenizer_fingerprint"] = identity["vocabulary_fingerprint"]
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, destination)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    identity_path = destination.with_suffix(destination.suffix + ".tokenizer.json")
    identity_path.write_text(json.dumps({"schema_version": 1, "identity": identity,
                                        "max_length": args.max_length, "prefix": args.prefix},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": count, "output": str(destination),
                      "tokenizer_identity": str(identity_path),
                      "pad_token_id": tokenizer.pad_token_id}, ensure_ascii=False))


if __name__ == "__main__":
    main()
