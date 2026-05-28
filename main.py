import logging
import pathlib
import argparse
import sys
import re

from src import *

class SchedulerArgsParser(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_strings=None):
        for value in values:
            m = re.fullmatch(r"(?P<arg>[a-z_]+)=(?P<val>(?:(?!0)|[-+]|(?=0+\.))(?:\d*\.)?\d+(?:e[+-]?\d+)?)", value)
            if m is None:
                raise ValueError(f"The parameter {value} was not recognized as a valid argument-value-pair!")
            namespace.scheduler_args.update({m.group("arg"): float(m.group("val"))})

def main():
    parser = argparse.ArgumentParser(description="A simple program to train and use diffusion models.")
    parser.add_argument("model", type=pathlib.Path, help="Path to the model checkpoints.")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Give additional output.")
    parser.add_argument("--seed", type=int, default=-1, help="Set a fixed seed.")
    parser.add_argument("--max-timeshift", type=int, default=500, help="The maximum number of time shifts.")
    parser.add_argument("--scheduler", type=str, default="linear", choices=["constant", "linear", "cosine", "sigmoid"], help="The noise schedule to use.")
    parser.add_argument("--scheduler-args", type=str, action=SchedulerArgsParser, nargs="+", default=dict(), help="Arguments of the used noise schduler except maximum timeshift.")
    subparsers = parser.add_subparsers(required=True, dest="action")
    train_parser = subparsers.add_parser("train", help="Train the model.")
    train_parser.add_argument("epochs", type=int, help="The number of epochs to train the model for.")
    train_parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate of the AdamW optimizer.")
    train_parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    train_parser.add_argument("--adamw-decay-rate", type=float, default=0.01, help="Decay rate of the AdamW optimizer.")
    train_parser.add_argument("--nohup", type=int, default=1, help="Specify the interval to print information when running in nohup.")
    train_parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("./mnist"), help="Path to the datasets.")
    train_parser.add_argument("--resume", action="store_true", help="Resume a previously interupted training.")
    train_parser.add_argument("--early-stopping", type=int, default=10, help="Stop training early if loss did not improve in the last N epochs.")
    test_parser = subparsers.add_parser("test", help="Compute some metrics over a test dataset.")
    test_parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    test_parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("./mnist"), help="Path to the datasets.")
    sample_parser = subparsers.add_parser("sample", help="Sample from the model using a condition.")
    sample_parser.add_argument("conditions", action="extend", nargs="+", type=int, choices=range(10), help="One or more conditions to use during sampling.")
    sample_parser.add_argument("--same-noise", action="store_true", help="Whether to use the same noise for all conditions during sampling.")
    sample_parser.add_argument("--subsample", type=int, default=0, help="The interval at which to store subsamples.")
    upsample_parser = subparsers.add_parser("upsample", help="Use upsample guidance to generate an image size which the model was not trained on.")
    upsample_parser.add_argument("conditions", action="extend", nargs="+", type=int, choices=range(10), help="One or more conditions to use during sampling.")
    upsample_parser.add_argument("--same-noise", action="store_true", help="Whether to use the same noise for all conditions during sampling.")
    upsample_parser.add_argument("--subsample", type=int, default=0, help="The interval at which to store subsamples.")
    upsample_parser.add_argument("--scale", type=int, default=2, help="The scale with which to upscale from the trained resolution.")
    upsample_parser.add_argument("--theta", type=float, default=1.3, help="")
    upsample_parser.add_argument("--eta", type=float, default=0.5, help="")
    upscale_parser = subparsers.add_parser("upscale", help="Upscale an existing image.")
    inpaint_parser = subparsers.add_parser("inpaint", help="Mask out image section and replace using inpainting.")
    args = parser.parse_args()
    args.model = args.model.resolve()
    logger = logging.getLogger("dfm")
    logger.setLevel(logging.DEBUG if args.verbose >= 2 else logging.INFO)
    logger.info(f"Running with parameters '{args}'.")
    match args.action:
        case "train":
            action = TrainAction(args, logger)
        case "test":
            action = TestAction(args, logger)
        case "sample":
            action = SampleAction(args, logger)
        case "upsample":
            action = UpsampleAction(args, logger)
        case "upscale":
            action = UpscaleAction(args, logger)
        case "inpaint":
            action = InpaintAction(args, logger)
        case _:
            raise ValueError("What happened? There is no matching action selected!")
    action()

if __name__ == "__main__":
    main()
