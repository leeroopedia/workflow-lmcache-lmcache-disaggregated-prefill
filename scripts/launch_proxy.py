#!/usr/bin/env python3
"""
Launch the disaggregated prefill proxy server.

The proxy sits between clients and the prefiller/decoder vLLM instances,
coordinating the full request lifecycle:
  client -> proxy -> prefiller (KV computation) -> NIXL transfer -> decoder (generation) -> client

Usage:
    python scripts/launch_proxy.py --port 9100 --prefiller-port 7100 --decoder-port 7200
    python scripts/launch_proxy.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def csv_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def csv_strs(s: str) -> list[str]:
    return [x.strip() for x in s.split(",")]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", type=str, default="localhost",
                        help="Proxy listen host (default: localhost)")
    parser.add_argument("--port", type=int, default=9100,
                        help="Proxy listen port (default: 9100)")
    parser.add_argument("--prefiller-host", type=csv_strs, default=["localhost"],
                        help="Prefiller host(s), comma-separated")
    parser.add_argument("--prefiller-port", type=csv_ints, default=[7100],
                        help="Prefiller port(s), comma-separated")
    parser.add_argument("--num-prefillers", type=int, default=1,
                        help="Number of prefiller instances (default: 1)")
    parser.add_argument("--decoder-host", type=csv_strs, default=["localhost"],
                        help="Decoder host(s), comma-separated")
    parser.add_argument("--decoder-port", type=csv_ints, default=[7200],
                        help="Decoder port(s), comma-separated")
    parser.add_argument("--decoder-init-port", type=csv_ints, default=[7300],
                        help="NIXL init port(s) for decoder, comma-separated")
    parser.add_argument("--decoder-alloc-port", type=csv_ints, default=[7400],
                        help="NIXL alloc port(s) for decoder, comma-separated")
    parser.add_argument("--num-decoders", type=int, default=1,
                        help="Number of decoder instances (default: 1)")
    parser.add_argument("--proxy-host", type=str, default="localhost",
                        help="ZMQ notification listen host (default: localhost)")
    parser.add_argument("--proxy-port", type=int, default=7500,
                        help="ZMQ notification listen port (default: 7500)")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info(
        "Starting disaggregated prefill proxy on %s:%d",
        args.host, args.port,
    )
    logger.info(
        "Prefiller(s): %s, Decoder(s): %s",
        list(zip(args.prefiller_host, args.prefiller_port)),
        list(zip(args.decoder_host, args.decoder_port)),
    )

    from src.proxy.server import create_app
    app = create_app(args)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
