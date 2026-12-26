"""Answers drawn at random, to see how often each comes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Sampling:
    """Answers drawn at random, as asked for with ``--samples``."""

    samples: int
    temperature: float
    top_p: float
    seed: int

    def sampler(self):
        from tensortrace.exec import Sampler

        return Sampler(self.temperature, self.top_p, self.seed)

    def shown(self) -> dict:
        return {"samples": self.samples, "temperature": self.temperature, "top_p": self.top_p,
                "seed": self.seed}

    @classmethod
    def asked(cls, args: argparse.Namespace) -> "Sampling | None":
        given = [args.temperature, args.top_p, args.seed]
        if args.samples < 0 or args.samples > 1000:
            raise ValueError("--samples must be from 1 to 1000")
        if not args.samples:
            if any(value is not None for value in given):
                raise ValueError("--temperature, --top-p and --seed need --samples")
            return None
        out = cls(args.samples, *(usual if value is None else value
                                  for value, usual in zip(given, (1.0, 1.0, 0))))
        if out.temperature == 0:
            raise ValueError("at temperature 0 every sample is the same; leave out --samples")
        out.sampler()               # refuses what makes no sense
        return out


def draw_options(parser) -> None:
    parser.add_argument("--samples", type=int, default=0, metavar="N",
                        help="also draw N answers at random, to see how often each comes")
    parser.add_argument("--temperature", type=float, default=None, metavar="T",
                        help="for --samples: 1 (default) uses the model's own "
                             "probabilities, less favors likely words")
    parser.add_argument("--top-p", type=float, default=None, metavar="P",
                        help="for --samples: only the likeliest tokens that together "
                             "reach this probability (default: 1, all)")
    parser.add_argument("--seed", type=int, default=None,
                        help="for --samples: another number draws other answers (default: 0)")
