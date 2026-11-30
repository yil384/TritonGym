"""CPU/CUDA correctness commands; no model calls and no official performance score."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .core import DEFAULT_PACK, PackError, check_candidate, final_check, load_pack, load_task, validate_pack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "check", "final"])
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--task")
    parser.add_argument("--code", type=Path)
    parser.add_argument("--cases-file", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-input-elements", type=int, default=8_388_608)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        pack = load_pack(args.pack)
        if args.command == "validate":
            result = validate_pack(pack, device=args.device, max_input_elements=args.max_input_elements)
            success = result["all_healthy"]
        else:
            if not args.task or args.code is None:
                parser.error("check/final require --task and --code")
            task = load_task(pack, args.task)
            code = args.code.read_bytes().decode("utf-8")
            options = {"protocol_version": pack["protocol_version"], "device": args.device,
                       "timeout": args.timeout, "max_input_elements": args.max_input_elements}
            if args.command == "check":
                if args.cases_file or args.expected_sha256:
                    parser.error("private cases and frozen hashes belong to the outer final command")
                result = check_candidate(task, code, **options)
                result["evaluation_split"] = "public"
            else:
                if args.cases_file is None or args.expected_sha256 is None:
                    parser.error("final requires --cases-file and --expected-sha256")
                result = final_check(task, code, cases_file=args.cases_file,
                                     expected_sha256=args.expected_sha256, **options)
            success = result["all_correct"]
        result["pack_sha256"] = hashlib.sha256(args.pack.read_bytes()).hexdigest()
    except (PackError, OSError, ValueError) as exc:
        result = {"status": "invalid_configuration", "message": str(exc)}
        success = False
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
