"""Data structures for multitemporal contrail fit results."""

import dataclasses
import enum
import hashlib
from typing import Any, Dict, Optional

import numpy as np
import numpy.typing as np_typing

from .. import single_frame_matching as matching_lib


@dataclasses.dataclass(frozen=True)
class MultitemporalFitScoreParams:
  c_slope: float = 0.08
  c_intercept: float = 0.2
  c_fit: float = 0
  c_num: float = 0
  c_age: float = 0
  c_primitive: float = 0.3


@dataclasses.dataclass(frozen=True)
class MultitemporalFitConfig:
  """Config for multitemporal fit."""

  score_params: MultitemporalFitScoreParams = dataclasses.field(
      default=MultitemporalFitScoreParams()
  )
  better_fit_thresh: float = 0.0
  min_match_score: float = 12
  max_allowed_slope: float = 13
  max_age_diff_hrs: float = 0.5
  expected_advection_steps: int = 12
  residual_threshold: float = 3.5
  allowed_frac_of_worst_same_contrail_score: float = 0.8
  allow_single_match_fits: bool = False
  random_seed: int = 42


class RejectionReason(enum.IntEnum):
  NOT_APPLICABLE = 0
  NO_FIT = 1
  MULTIFRAME_FIT_SUPERSEDES_SINGLE = 2
  DEPRECATED = 3  # Formerly BETTER_FIT_FOUND_LARGE_THRESH
  COMMON_CONTRAILS_WITH_EARLIER_FIT = 4
  BETTER_FIT_FOUND = 5
  SINGLE_FRAME_DISALLOWED = 6


@dataclasses.dataclass(frozen=True)
class MultitemporalFit:
  """Parameters of a multitemporal fit to flight-contrail matches."""

  flight_id: str
  matches: tuple[matching_lib.ContrailMatchScore, ...]
  slope: float
  intercept: float
  r_squared: Optional[float]
  rejection_reason: RejectionReason = RejectionReason.NOT_APPLICABLE
  flight_causing_rejection: Optional[str] = None
  config: MultitemporalFitConfig = dataclasses.field(
      default=MultitemporalFitConfig()
  )

  def __post_init__(self):
    for field in (
        'slope',
        'intercept',
        'r_squared',
        'flight_id',
        'flight_causing_rejection',
    ):
      value = getattr(self, field)
      if isinstance(value, (np.number, np.ndarray)):
        # The way to set a value on a frozen dataclass.
        object.__setattr__(self, field, value.item())

  @property
  def youngest_match_age_hrs(self) -> float:
    return np.min(
        np.array([m.score_components.age_hrs for m in self.matches])
    ).item()

  @property
  def num_frames(self) -> int:
    return len(set(m.contrail.timestamp for m in self.matches))

  @property
  def min_match_score(self) -> float:
    return np.min([m.score for m in self.matches])

  @property
  def same_contrail_score(self) -> float:
    """How likely is it that this fit is actually all the same contrail?"""
    if len(self.matches) == 1:
      return 0

    r_squared = self.r_squared if self.r_squared is not None else -100

    return (
        self.config.score_params.c_slope * np.abs(self.slope)
        + self.config.score_params.c_fit * (1 - r_squared)
        + (
            self.config.score_params.c_num
            * np.maximum(
                self.config.expected_advection_steps - self.num_frames, 0
            )
            / self.config.expected_advection_steps
        )
    )

  @classmethod
  def worst_possible_same_contrail_score(
      cls, config: MultitemporalFitConfig
  ) -> float:
    # Assume worst case is 2 frames with max residuals and max slope and max age
    # diff.
    return (
        config.score_params.c_slope * config.max_allowed_slope
        # With 2 frames R^2 should always be 1, but we instead set it to 0 to
        # as a reasonable lowest value we will care about.
        + config.score_params.c_fit
        + config.score_params.c_num
        * np.maximum(config.expected_advection_steps - 2, 0)
        / config.expected_advection_steps
    )

  @property
  def score(self) -> float:
    if len(self.matches) == 1:
      return self.matches[0].score

    return (
        self.same_contrail_score
        + self.config.score_params.c_intercept * np.abs(self.intercept)
        + self.config.score_params.c_age * self.youngest_match_age_hrs
        + self.config.score_params.c_primitive * self.min_match_score
    )

  @property
  def id(self) -> str:
    """Returns a semi-unique 12 characters long identifier for this fit."""
    reproducible_repr = ';'.join([
        self.flight_id,
        f'{self.slope:.4f}',
        f'{self.intercept:.4f}',
        *[m.contrail.id() for m in self.matches],
    ])
    return hashlib.md5(
        reproducible_repr.encode('utf8'), usedforsecurity=False
    ).hexdigest()[:12]

  @classmethod
  def debug_fields(cls) -> list[tuple[str, np_typing.DTypeLike]]:
    return [
        ('slope', np.float32),
        ('intercept', np.float32),
        ('r_squared', np.float32),
        ('youngest_match_age_hrs', np.float32),
        ('num_frames', np.int16),
        ('min_match_score', np.float32),
        ('rejection_reason', np.int16),
        # Serializes flight ID as fixed-size chars, max len 22.
        ('flight_causing_rejection', np.dtype('U22')),
    ]

  def debug_dict(self) -> Dict[str, Any]:
    return {f: getattr(self, f) for (f, _) in self.debug_fields()}


@dataclasses.dataclass(frozen=True)
class RejectedMultitemporalFit(MultitemporalFit):
  """A container for primitive matches that aren't included in Fits."""

  slope: float = 0
  intercept: float = 0
  r_squared: Optional[float] = 0

  def __post_init__(self):
    if self.rejection_reason == RejectionReason.NOT_APPLICABLE:
      raise ValueError(
          'RejectedMultitemporalFit must have a valid rejection_reason.'
      )
    if len(self.matches) != 1:
      raise ValueError('RejectedMultitemporalFit must have exactly one match.')

  @property
  def score(self) -> float:
    return 100
