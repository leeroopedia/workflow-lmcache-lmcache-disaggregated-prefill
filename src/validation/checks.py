"""
Environment validation for disaggregated prefill deployment.

Checks GPU availability, required Python packages, and HuggingFace
authentication before launching the workflow.
"""

import importlib
import logging
import os
import shutil
import subprocess
import sys
from typing import Optional

logger = logging.getLogger(__name__)

REQUIRED_PACKAGES = ["lmcache", "nixl", "vllm", "zmq", "httpx"]
OPTIONAL_PACKAGES = ["pandas", "datasets"]


def check_hf_token(token: Optional[str] = None) -> str:
    """Validate that a HuggingFace token is available and well-formed.

    Args:
        token: Explicit token string. Falls back to HF_TOKEN env var.

    Returns:
        The validated token string.

    Raises:
        EnvironmentError: If no token is found or it has an invalid format.
    """
    token = token or os.environ.get("HF_TOKEN", "")
    if not token:
        raise EnvironmentError(
            "HF_TOKEN is not set. Export it or pass --hf-token. "
            "Get one at https://huggingface.co/settings/tokens"
        )
    if not token.startswith("hf_"):
        raise EnvironmentError(
            "HF_TOKEN does not look like a valid HuggingFace token "
            "(expected prefix 'hf_')."
        )
    logger.info("HF_TOKEN is set and valid.")
    return token


def check_gpu_count(minimum: int = 2) -> int:
    """Verify that enough NVIDIA GPUs are available.

    Args:
        minimum: Minimum number of GPUs required.

    Returns:
        The number of GPUs detected.

    Raises:
        EnvironmentError: If nvidia-smi is missing or too few GPUs found.
    """
    if not shutil.which("nvidia-smi"):
        raise EnvironmentError(
            "nvidia-smi not found. NVIDIA drivers must be installed."
        )
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise EnvironmentError(f"nvidia-smi failed: {result.stderr.strip()}")

    num_gpus = len([line for line in result.stdout.strip().splitlines() if line])
    if num_gpus < minimum:
        raise EnvironmentError(
            f"Need at least {minimum} GPUs for disaggregated prefill, "
            f"but only found {num_gpus}."
        )
    logger.info("Found %d GPUs (minimum %d required).", num_gpus, minimum)
    return num_gpus


def check_python_package(package_name: str) -> bool:
    """Check whether a Python package is importable.

    Args:
        package_name: Top-level import name (e.g. ``zmq``).

    Returns:
        True if the package can be imported.

    Raises:
        ImportError: If the package cannot be imported.
    """
    try:
        importlib.import_module(package_name)
        logger.info("Package '%s' is available.", package_name)
        return True
    except ImportError:
        install_hint = (
            "Refer to https://github.com/ai-dynamo/nixl for installation."
            if package_name == "nixl"
            else f"Install with: pip install {package_name}"
        )
        raise ImportError(
            f"Required package '{package_name}' is not installed. {install_hint}"
        )


def validate_environment(
    min_gpus: int = 2,
    hf_token: Optional[str] = None,
    skip_gpu_check: bool = False,
) -> dict:
    """Run all prerequisite checks for the disaggregated prefill workflow.

    Args:
        min_gpus: Minimum GPU count required.
        hf_token: Optional explicit HuggingFace token.
        skip_gpu_check: Skip GPU validation (useful for config-only testing).

    Returns:
        Dict with validation results including gpu_count and token.

    Raises:
        EnvironmentError: On any failed check.
        ImportError: If a required package is missing.
    """
    results = {}

    # Check HuggingFace token
    results["hf_token"] = check_hf_token(hf_token)

    # Check GPUs
    if not skip_gpu_check:
        results["gpu_count"] = check_gpu_count(min_gpus)
    else:
        logger.info("GPU check skipped.")
        results["gpu_count"] = 0

    # Check required packages
    for pkg in REQUIRED_PACKAGES:
        check_python_package(pkg)

    # Warn about optional packages
    for pkg in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            logger.warning(
                "Optional package '%s' is not installed. "
                "Some benchmarking features may be unavailable.",
                pkg,
            )

    logger.info("All prerequisite checks passed.")
    return results
