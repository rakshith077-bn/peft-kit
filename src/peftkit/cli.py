"""The ``peftkit`` command-line interface."""

import typer
from transformers.utils import logging as hf_logging

from peftkit import __version__
from peftkit.extract import extract
from peftkit.finetune import train
from peftkit.predict import predict

app = typer.Typer(
    help="LoRA fine-tuning of Vision Transformers for image classification.",
    no_args_is_help=True,
    add_completion=False,
)
app.command()(train)
app.command()(predict)
app.command()(extract)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"peftkit {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    # Hide transformers' warnings about the replaced classifier head; they are expected here.
    hf_logging.set_verbosity_error()
