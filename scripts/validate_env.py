#!/usr/bin/env python3
"""
Validate environment prerequisites for disaggregated prefill.

Checks GPU availability, required Python packages, and HuggingFace
authentication. Run this before deploying the workflow.

Usage:
    python scripts/validate_env.py
    python scripts/validate_env.py --min-gpus 4
    python scripts/validate_env.py --skip-gpu-check
    python scripts/validate_env.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--min-gpus", type=int, default=2,
                        help="Minimum GPU count (default: 2)")
    parser.add_argument("--skip-gpu-check", action="store_true",
                        help="Skip GPU validation")
    parser.add_argument("--hf-token", type=str, default=None,
                        help="HuggingFace token (defaults to HF_TOKEN env var)")
    return parser.parse_args()


def main():
    args = parse_args()
    from src.validation.checks import validate_environment

    try:
        results = validate_environment(
            min_gpus=args.min_gpus,
            hf_token=args.hf_token,
            skip_gpu_check=args.skip_gpu_check,
        )
        logger.info("Environment validation passed.")
        if results.get("gpu_count"):
            logger.info("  GPUs detected: %d", results["gpu_count"])
        logger.info("  HF_TOKEN: set and valid")
    except (EnvironmentError, ImportError) as e:
        logger.error("Validation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
