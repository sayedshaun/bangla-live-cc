"""Entrypoint. Resolves the container flags into settings, then serves."""

import argparse

import uvicorn
from loguru import logger

from src.core.config import settings
from src.core.logging import configure_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the two knobs the image exposes; everything else is fixed in
    src/core/config.py and shipped."""
    parser = argparse.ArgumentParser(
        prog="live-cc", description="Bengali live captions over a WebSocket."
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=settings.PROVIDER,
        help="where to run the model (default: %(default)s). cuda also needs "
        "`docker run --gpus all`; without a usable GPU it falls back to cpu.",
    )
    parser.add_argument(
        "--interim",
        type=float,
        default=settings.LIVE_CC_INTERIM_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="how often the in-progress caption refreshes (default: "
        "%(default)s). 0 sends final captions only, which is the cheapest.",
    )
    args = parser.parse_args(argv)
    if args.interim < 0:
        parser.error("--interim cannot be negative")
    return args


def main(argv: list[str] | None = None) -> None:
    """Serve until interrupted. The app is imported after settings are
    resolved, because importing it builds the app whose lifespan reads them."""
    args = parse_args(argv)
    settings.PROVIDER = args.device
    settings.LIVE_CC_INTERIM_INTERVAL_SECONDS = args.interim

    configure_logging()

    from src.livecc.app import app

    logger.info(
        f"Starting live-cc on 0.0.0.0:{settings.PORT} "
        f"(device={args.device}, interim={args.interim}s)"
    )
    uvicorn.run(app, host="0.0.0.0", port=settings.PORT)


if __name__ == "__main__":
    main()
