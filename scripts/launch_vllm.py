#!/usr/bin/env python3
"""
Launch a single vLLM instance as a prefiller or decoder.

Usage:
    python scripts/launch_vllm.py prefiller --config config/1p1d/prefiller.yaml
    python scripts/launch_vllm.py decoder   --config config/1p1d/decoder.yaml
    python scripts/launch_vllm.py --help
"""

import argparse
import logging
import signal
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
    parser.add_argument(
        "role", choices=["prefiller", "decoder"],
        help="Instance role: 'prefiller' (KV producer) or 'decoder' (KV consumer)",
    )
    parser.add_argument(
        "--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model name (default: meta-llama/Llama-3.1-8B-Instruct)",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the LMCache YAML config file for this role",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="vLLM serving port (default: 7100 for prefiller, 7200 for decoder)",
    )
    parser.add_argument(
        "--gpu-device", type=int, default=None,
        help="CUDA device ID (default: 0 for prefiller, 1 for decoder)",
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help="Path to redirect instance logs (default: stdout)",
    )
    parser.add_argument(
        "--no-enforce-eager", action="store_true",
        help="Disable --enforce-eager flag for vLLM",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from src.launcher.vllm_launcher import (
        VLLMInstanceConfig,
        launch_instance,
        wait_for_server,
        terminate_processes,
    )

    # Set role-specific defaults
    if args.port is None:
        args.port = 7100 if args.role == "prefiller" else 7200
    if args.gpu_device is None:
        args.gpu_device = 0 if args.role == "prefiller" else 1

    config_path = str(Path(args.config).resolve())
    config = VLLMInstanceConfig(
        role=args.role,
        model=args.model,
        port=args.port,
        gpu_device=args.gpu_device,
        lmcache_config_file=config_path,
        enforce_eager=not args.no_enforce_eager,
    )

    proc = launch_instance(config, log_file=args.log_file)

    # Handle graceful shutdown
    def shutdown(signum, frame):
        logger.info("Received signal %d, shutting down...", signum)
        terminate_processes([proc])
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Wait for server to be ready
    ready = wait_for_server(args.port)
    if not ready:
        logger.error("Server failed to start. Check logs for details.")
        terminate_processes([proc])
        sys.exit(1)

    logger.info("%s is ready on port %d.", args.role.capitalize(), args.port)

    # Block until the subprocess exits
    try:
        proc.wait()
    except KeyboardInterrupt:
        terminate_processes([proc])


if __name__ == "__main__":
    main()
