# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Command line of the machine tuner: ``python -m ventorum.hardware`` or ``ventorum-tune``."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Return the exit code."""
    parser = argparse.ArgumentParser(prog="ventorum-tune", description="Tune Ventorum for this machine.")
    parser.add_argument("command", nargs="?", default="tune", choices=("tune", "show", "path"),
                        help="tune (default): measure and save the profile; show: print the profile; path: print its file")
    parser.add_argument("--quick", action="store_true", help="skip the large cases")
    parser.add_argument("--max-threads", type=int, metavar="N", help="limit tuning to N CPU threads")
    parser.add_argument("--no-gpu", action="store_true", help="run all tuning workloads on the CPU")
    args = parser.parse_args(argv)

    from ventorum.core.errors import InputError
    from ventorum.hardware import active_profile, profile_path, read_profile, tune_machine

    if args.command == "path":
        print(profile_path())
        return 0
    if args.command == "show":
        data = read_profile()
        if data is None:
            print("No profile. Run: ventorum-tune")
            return 1
        print(json.dumps(data, indent=2, sort_keys=True))
        print("Matches this machine:", active_profile() is not None)
        return 0
    try:
        profile = tune_machine(quick=args.quick, max_threads=args.max_threads, no_gpu=args.no_gpu)
    except InputError as exc:
        print(f"ventorum-tune: {exc}", file=sys.stderr)
        return 1
    # A warning gave the reason of a profile that is not saved.
    return 1 if profile and profile.get("saved") is False else 0


if __name__ == "__main__":
    sys.exit(main())
