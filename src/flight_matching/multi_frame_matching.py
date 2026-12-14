"""A multitemporal flight matching implementation."""

import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import itertools
from typing import Optional, Tuple, cast

import geojson
import numpy as np
from pycontrails.core import flight
import sklearn
import sklearn.exceptions
import sklearn.linear_model
import sklearn.utils

from . import single_frame_matching as matching_lib
from .utils import multitemporal_fit


def split_obviously_different_contrails(
    matches: list[matching_lib.ContrailMatchScore],
) -> list[int]:
  """Split up matches that are obviously different physical contrails.

  The overall approach is to find subsets of the matches that match to distinct
  sets of flight parcels, since, assuming there isn't massive advection error,
  that indicates that each subset is a distinct physical contrail.

  The algorithm creates 3 parallel lists, each with length 2*len(matches):
    (1) the start and end parcel timestamps of each match.
    (2) a value of +1 for each start timestamp and -1 for each end timestamp in
      (1).
    (3) the index of the match in `matches` that each entry in the other lists
      corresponds to.

  We sort all lists according to the timestamps in (1). We then compute a
  cumulative sum of the sorted (2), which results in a 0 value corresponding to
  all end parcel timestamps where there are no unmatched start parcel
  timestamps, indicating a boundary of matches to distinct physical contrails.
  We can then split the matches into groups based on the match indices in (3)
  that are between 0 values in the cumulative sum.

  Args:
    matches: Match results for a single flight.

  Returns:
    A list with the same length as `matches` with values between 0 and
    num_groups - 1, where the value corresponding to each match indicates which
    group it is a part of.
  """
  times = []
  start_end = []
  match_idx = []
  for i, m in enumerate(matches):
    times.append(m.overlap_start_timestamp)
    start_end.append(1)
    match_idx.append(i)
    times.append(m.overlap_end_timestamp)
    start_end.append(-1)
    match_idx.append(i)
  times = np.array(times)
  start_end = np.array(start_end)
  match_idx = np.array(match_idx)
  sort_order = np.argsort(times)
  start_end = np.take_along_axis(start_end, sort_order, 0)
  match_idx = np.take_along_axis(match_idx, sort_order, 0)
  num_open_intervals = np.cumsum(start_end)
  gaps = np.nonzero(num_open_intervals == 0)[0]
  output_map = [-1] * len(matches)
  range_start = 0
  for i, g in enumerate(gaps):
    match_group = np.unique(match_idx[range_start : g + 1])
    for m_idx in match_group:
      output_map[m_idx] = i + 1
    range_start = g + 1
  return output_map


def reject_matches(
    indata: Tuple[
        matching_lib.LinearContrail,
        Iterable[multitemporal_fit.MultitemporalFit],
    ],
    config: multitemporal_fit.MultitemporalFitConfig,
) -> Iterable[Tuple[str, multitemporal_fit.RejectedMultitemporalFit]]:
  """Compare multiple fits to the same contrail and reject the less good ones.

  The rejections manifest as a set of matches that will be excluded from the
  next attempt to compute multitemporal fits.

  For a given set of fits that include matches to the same contrail, rejections
  can take the following forms (in order):
  * If there are fits with more than timestamp, reject all fits that are a
    single timestamp.
  * Reject all fits whose fit score is more than BETTER_FIT_LARGE_THRESH higher
    than the lowest fit score.
  * If any 2 fits share more than 1 contrail, and one of the fits includes a
    contrail detected at a time before the flight parcels of the other fit were
    created, reject the other fit.
  * Reject the matches to this contrail if they are part of a fit whose score is
    more than BETTER_FIT_SMALL_THRESH higher than the best remaining fit to this
    contrail.
  The output rejected matches will be the union of the individual rejected
  matches, and the constituent matches of all the rejected fits.

  Args:
    indata: A tuple of a contrail detection and an iterable of fits that include
      matches to that contrail.
    config: Settings to use.

  Yields:
    Rejected matches, wrapped in multitemporal_fit.RejectedMultitemporalFit,
    keyed by flight id.
  """
  contrail, fits = indata
  fits = set(fits)
  # Values are tuples of (RejectionReason, flight_id of better fit)
  rejected_matches = dict()
  # First, if there are multitemporal fits to this contrail, reject all
  # unitemporal "fits".
  if any(fit.num_frames >= 2 for fit in fits):
    single_frame_fits = []
    best_multiframe_fit = None
    for fit in fits:
      if fit.num_frames < 2:
        single_frame_fits.append(fit)
      else:
        # For now we pick the fit with the best same_contrail_score as the
        # rejecting flight. This is mostly to make it deterministic which is the
        # rejecting flight, but in the future we may be able to use this logic
        # to determine criteria for when to keep a single-frame match even in
        # the presence of a multiframe fit.
        if (
            best_multiframe_fit is None
            or fit.same_contrail_score > best_multiframe_fit.same_contrail_score
        ):
          best_multiframe_fit = fit
    assert best_multiframe_fit is not None
    for fit in single_frame_fits:
      rejected_matches[fit.matches[0]] = (
          multitemporal_fit.RejectionReason.MULTIFRAME_FIT_SUPERSEDES_SINGLE,
          best_multiframe_fit.flight_id,
      )

  # If another good scoring fit has at least 2 of the same contrails, and also
  # has contrails detected before this flight passed through, invalidate the
  # common matches in the later flight.
  fits = list(fits)
  for i, fit in enumerate(fits):
    fit_contrails = set(m.contrail for m in fit.matches)
    fit_earliest_contrail_timestamp = np.min(
        [c.timestamp for c in fit_contrails]
    )
    fit_earliest_flight_timestamp = np.min(
        [m.overlap_start_timestamp for m in fit.matches]
    )
    for other_fit in fits[i + 1 :]:
      other_fit_contrails = set(m.contrail for m in other_fit.matches)
      common_contrails = fit_contrails.intersection(other_fit_contrails)
      if len(common_contrails) >= 2:
        other_fit_earliest_contrail_timestamp = np.min(
            [c.timestamp for c in other_fit_contrails]
        )
        other_fit_earliest_flight_timestamp = np.min(
            [m.overlap_start_timestamp for m in other_fit.matches]
        )
        if (
            fit_earliest_contrail_timestamp
            < other_fit_earliest_flight_timestamp
        ):
          matches_to_common_contrails = [
              m for m in other_fit.matches if m.contrail in common_contrails
          ]
          for m in matches_to_common_contrails:
            rejected_matches[m] = rejected_matches.get(
                m,
                (
                    multitemporal_fit.RejectionReason.COMMON_CONTRAILS_WITH_EARLIER_FIT,
                    fit.flight_id,
                ),
            )
        elif (
            other_fit_earliest_contrail_timestamp
            < fit_earliest_flight_timestamp
        ):
          matches_to_common_contrails = [
              m for m in fit.matches if m.contrail in common_contrails
          ]
          for m in matches_to_common_contrails:
            rejected_matches[m] = rejected_matches.get(
                m,
                (
                    multitemporal_fit.RejectionReason.COMMON_CONTRAILS_WITH_EARLIER_FIT,
                    other_fit.flight_id,
                ),
            )

  # Now use a threshold to remove any remaining matches to this contrail
  # that are part of fits whose score is more than the threshold worse than the
  # best remaining fit.
  remaining_fits = [
      fit
      for fit in sorted(fits, key=lambda fit: fit.score)
      if any(
          m.contrail == contrail and m not in rejected_matches
          for m in fit.matches
      )
  ]
  if remaining_fits:
    for fit in remaining_fits:
      if fit.score - remaining_fits[0].score > config.better_fit_thresh:
        for m in fit.matches:
          if m.contrail == contrail:
            rejected_matches[m] = (
                multitemporal_fit.RejectionReason.BETTER_FIT_FOUND,
                remaining_fits[0].flight_id,
            )

  for m, (
      rejection_reason,
      flight_causing_rejection,
  ) in rejected_matches.items():
    yield (
        m.flight_id,
        multitemporal_fit.RejectedMultitemporalFit(
            m.flight_id,
            tuple([m]),
            rejection_reason=rejection_reason,
            flight_causing_rejection=flight_causing_rejection,
        ),
    )


def process_multitemporal_match_inputs(
    match_data: Mapping[
        str,
        Iterable[
            matching_lib.ContrailMatchScore
            | multitemporal_fit.RejectedMultitemporalFit
        ],
    ],
    config: multitemporal_fit.MultitemporalFitConfig,
) -> tuple[
    list[matching_lib.ContrailMatchScore],
    list[multitemporal_fit.RejectedMultitemporalFit],
]:
  """Validates multitemporal match inputs and resolves it into a set of matches.

  Args:
    match_data: A dictionary with a key 'matches' and optionally also a key
      'rejected_matches'. The values for both are iterables of primitive
      matches. If 'rejected_matches' are present, they are expected to be a
      subset of 'matches' and they will be ineligible for line fitting.
    config: Settings to use.

  Returns:
    A list of matches that should be used for line fitting and a list of matches
    that have already been rejected as candidates.

  Raises:
    ValueError if there are keys in the dictionary other than the expected ones.
  """
  if not set(match_data.keys()).issubset(set(['matches', 'rejected_matches'])):
    key_diff = set(match_data.keys()) - set(['matches', 'rejected_matches'])
    raise ValueError(f'Unexpected key(s) in input match_data: {key_diff}')
  matches = cast(
      Iterable[matching_lib.ContrailMatchScore], match_data['matches']
  )
  matches = set([m for m in matches if m.score <= config.min_match_score])
  if 'rejected_matches' in match_data:
    rejected_fits = cast(
        Iterable[multitemporal_fit.RejectedMultitemporalFit],
        match_data['rejected_matches'],
    )
    rejected_fits = list(rejected_fits)
    matches.difference_update(set(r.matches[0] for r in rejected_fits))
    # Matches can be rejected multiple times because reject_matches() is called
    # once per contrail, and it sometimes rejects all matches in a fit, not just
    # the one corresponding to the contrail it was operating on. We only want a
    # single output from this pipeline per flight-contrail pair, so here we
    # will only keep the rejection with the lowest value RejectionReason.
    rejected_fits_by_match = collections.defaultdict(list)
    for r in rejected_fits:
      rejected_fits_by_match[r.matches[0]].append(r)
    rejected_fits = []
    for fs in rejected_fits_by_match.values():
      if len(fs) > 1:
        fs = sorted(fs, key=lambda x: x.rejection_reason)
      rejected_fits.append(fs[0])
  else:
    rejected_fits = []

  # We don't actually care about the ordering, but we want the matching to be
  # deterministic, so we sort here.
  matches = sorted(list(matches), key=lambda x: x.score)
  rejected_fits = sorted(list(rejected_fits), key=lambda x: x.score)
  return matches, rejected_fits


class PrimitiveMatchRegressor(sklearn.linear_model.LinearRegression):
  """LinearRegressor that operates on primitive match objects."""

  def __init__(
      self,
      config: multitemporal_fit.MultitemporalFitConfig,
      fit_intercept: bool = True,
      copy_X: bool = True,  # pylint: disable=invalid-name
      n_jobs: int | None = None,
      positive: bool = False,
  ):
    super().__init__(
        fit_intercept=fit_intercept,
        copy_X=copy_X,
        n_jobs=n_jobs,
        positive=positive,
    )
    self.config = config

  def _x(
      self,
      matches: list[matching_lib.ContrailMatchScore],
      first_timestamp: int,
      first_age: float,
  ) -> np.ndarray:
    return np.array([
        [first_age + (m.contrail.timestamp - first_timestamp) / 3600]
        for m in matches
    ])

  def _y(self, matches: list[matching_lib.ContrailMatchScore]) -> np.ndarray:
    return np.array([m.score_components.w_offset for m in matches])

  def fit(
      self,
      matches: list[matching_lib.ContrailMatchScore],
      sample_weight: Optional[np.ndarray] = None,
  ) -> 'PrimitiveMatchRegressor':
    first_match = np.argmin([m.contrail.timestamp for m in matches])
    self.first_timestamp_ = matches[first_match].contrail.timestamp
    self.first_age_ = matches[first_match].score_components.age_hrs
    return super().fit(
        self._x(matches, self.first_timestamp_, self.first_age_),  # pyrefly: ignore[bad-argument-type]
        self._y(matches),
        sample_weight=sample_weight,
    )

  def predict(
      self, matches: list[matching_lib.ContrailMatchScore]
  ) -> np.ndarray:
    return super().predict(
        self._x(matches, self.first_timestamp_, self.first_age_)  # pyrefly: ignore[bad-argument-type]
    )

  def residuals(
      self, matches: list[matching_lib.ContrailMatchScore]
  ) -> np.ndarray:
    return (self._y(matches) - self.predict(matches)) ** 2

  def r2_score(
      self,
      matches: list[matching_lib.ContrailMatchScore],
      sample_weight: Optional[np.ndarray] = None,
  ) -> float:
    return sklearn.metrics.r2_score(
        self._y(matches), self.predict(matches), sample_weight=sample_weight
    )

  def score(  # pyrefly: ignore[bad-override]
      self,
      matches: list[matching_lib.ContrailMatchScore],
      sample_weight: Optional[np.ndarray] = None,
  ) -> float:
    # NOTE: Lower score is better.
    return make_fit_result(self, matches, self.config).same_contrail_score


def make_fit_result(
    estimator: PrimitiveMatchRegressor,
    matches: list[matching_lib.ContrailMatchScore],
    config: multitemporal_fit.MultitemporalFitConfig,
) -> multitemporal_fit.MultitemporalFit:
  """Computes a MultitemporaFit result from a RANSAC regressor and data."""

  if len(matches) >= 2:
    r_squared = estimator.r2_score(
        matches,
    )
  else:
    r_squared = None

  return multitemporal_fit.MultitemporalFit(
      matches[0].flight_id,
      tuple(matches),
      estimator.coef_[0],
      estimator.intercept_,
      r_squared,
      config=config,
  )


def is_data_subset_valid(
    matches: list[matching_lib.ContrailMatchScore],
    config: multitemporal_fit.MultitemporalFitConfig,
) -> bool:
  """Whether a given subset of matches should even be considered for a fit.

  Args:
    matches: The subset of matches that have been sampled. Must have length 2.
    config: Settings to use.

  Returns:
    True if we should bother trying to fit a line to these points.
  """
  assert len(matches) == 2
  w_offsets = [m.score_components.w_offset for m in matches]
  start_timestamps = [m.overlap_start_timestamp for m in matches]
  end_timestamps = [m.overlap_end_timestamp for m in matches]
  contrail_timestamps = [m.contrail.timestamp for m in matches]
  timestamp_delta = (
      np.abs(contrail_timestamps[0] - contrail_timestamps[1]) / 3600
  )
  if timestamp_delta == 0 or timestamp_delta > config.max_age_diff_hrs:
    output = False
  else:
    w_offset_delta = w_offsets[0] - w_offsets[1]  # pyrefly: ignore[unsupported-operation]
    output = np.abs(w_offset_delta / timestamp_delta) < config.max_allowed_slope
  # Check if the two contrails overlap the same parcel timestamps.
  if (
      start_timestamps[0] >= end_timestamps[1]
      or start_timestamps[1] >= end_timestamps[0]
  ):
    output = False
  return output


class NoFitsFoundError(Exception):
  """Indicates that ConSACRegressor failed to find any valid fits.

  This isn't really an error, but the style guide insists that all exception
  names end in Error.
  """


class ConSACRegressor(
    sklearn.base.MetaEstimatorMixin,
    sklearn.base.RegressorMixin,
    sklearn.base.BaseEstimator,
):
  """Regresses linear fits to contrail matches.

  Similar to RANSAC, but usually does an exhaustive search of sample pairs
  rather than sampling with replacement, which doesn't work so well with small
  sample sizes.
  """

  # Fields that get initialized in fit(), and can't be created in __init__
  # because sklearn.utils.validation.check_is_fitted assumes that the presence
  # of fields with names ending in _ are indicators that an estimator has been
  # fit.
  estimator_: PrimitiveMatchRegressor
  inlier_matches_: list[matching_lib.ContrailMatchScore]

  def __init__(
      self,
      *,
      config: multitemporal_fit.MultitemporalFitConfig,
      is_data_valid: Optional[
          Callable[
              [
                  list[matching_lib.ContrailMatchScore],
                  multitemporal_fit.MultitemporalFitConfig,
              ],
              bool,
          ]
      ] = None,
      is_model_valid: Optional[
          Callable[
              [
                  PrimitiveMatchRegressor,
                  list[matching_lib.ContrailMatchScore],
                  multitemporal_fit.MultitemporalFitConfig,
              ],
              bool,
          ]
      ] = None,
      max_trials: int = 100,
  ):
    self.residual_threshold = config.residual_threshold
    self.is_data_valid = is_data_valid
    self.is_model_valid = is_model_valid
    self.max_trials = max_trials
    self.random_state = np.random.RandomState(config.random_seed)
    self.config = config

  def fit(
      self, matches: list[matching_lib.ContrailMatchScore]
  ) -> 'ConSACRegressor':
    estimator = PrimitiveMatchRegressor(self.config)

    # NOTE: This will need to increase if we move beyond 2D, e.g. if we
    # start fitting on theta.
    sample_size = 2

    random_state = sklearn.utils.check_random_state(self.random_state)

    n_inliers_best = 1
    score_best = np.inf
    match_inlier_best = None

    # number of data samples
    n_samples = len(matches)
    sample_idxs = np.arange(n_samples)
    all_combinations = np.array(
        list(itertools.combinations(sample_idxs, sample_size))
    )
    random_state.shuffle(all_combinations)

    self.n_trials_ = 0
    while self.n_trials_ < min(self.max_trials, all_combinations.shape[0]):
      # choose random sample set
      seed_pair_idxs = all_combinations[self.n_trials_]
      seed_pair = [matches[idx] for idx in seed_pair_idxs]

      self.n_trials_ += 1

      # check if random sample set is valid
      if self.is_data_valid is not None and not self.is_data_valid(
          seed_pair, self.config
      ):
        continue

      # fit model for current random sample set
      estimator.fit(seed_pair)

      # check if estimated model is valid
      if self.is_model_valid is not None and not self.is_model_valid(
          estimator, seed_pair, self.config
      ):
        continue

      # residuals of all data for current random sample model
      residuals_subset = estimator.residuals(matches)

      # classify data into inliers and outliers
      inlier_mask_subset = residuals_subset <= self.residual_threshold
      inlier_subset = list(itertools.compress(matches, inlier_mask_subset))
      # Make sure that all inliers have formation timestamp overlap with the
      # seed contrail pair.
      seed_start_timestamp = np.min(
          [m.overlap_start_timestamp for m in seed_pair]
      )
      seed_end_timestamp = np.max([m.overlap_end_timestamp for m in seed_pair])
      inlier_subset = [
          m
          for m in inlier_subset
          if (m.overlap_start_timestamp <= seed_end_timestamp)
          and (m.overlap_end_timestamp >= seed_start_timestamp)
      ]
      n_inliers_subset = len(inlier_subset)

      # less inliers -> skip current random sample
      if n_inliers_subset < n_inliers_best:
        continue

      # score of inlier data set
      score_subset = estimator.score(inlier_subset)

      if (
          score_subset
          > self.config.allowed_frac_of_worst_same_contrail_score
          * multitemporal_fit.MultitemporalFit.worst_possible_same_contrail_score(
              self.config
          )
      ):
        continue

      # same number of inliers but worse score -> skip current random
      # sample
      if n_inliers_subset == n_inliers_best and score_subset > score_best:
        continue

      # save current random sample as best sample
      n_inliers_best = n_inliers_subset
      score_best = score_subset
      match_inlier_best = inlier_subset

    # if none of the iterations met the required criteria
    if match_inlier_best is None:
      raise NoFitsFoundError()

    # estimate final model using all inliers
    estimator.fit(list(match_inlier_best))

    self.estimator_ = estimator
    self.inlier_matches_ = match_inlier_best
    return self

  def score(self, matches: list[matching_lib.ContrailMatchScore]) -> float:  # pyrefly: ignore[bad-override]
    sklearn.utils.validation.check_is_fitted(self)
    return self.estimator_.score(matches)


def multitemporal_match_fitting(
    match_data: Mapping[
        str,
        Iterable[
            matching_lib.ContrailMatchScore
            | multitemporal_fit.RejectedMultitemporalFit
        ],
    ],
    config: multitemporal_fit.MultitemporalFitConfig,
    output_rejected_matches: bool = False,
) -> Iterable[multitemporal_fit.MultitemporalFit]:
  """Computes multitemporal match fits.

  Tries to fit one or more lines to the w_offset x advection_age points defined
  by the input primitive matches. Uses RANSAC to find the best line fits.

  Args:
    match_data: A dictionary with a key 'matches' and optionally also a key
      'rejected_matches'. The values for both are iterables of primitive
      matches. If 'rejected_matches' are present, they are expected to be a
      subset of 'matches' and they will be ineligible for line fitting.
    config: Settings to use.
    output_rejected_matches: If true, matches that either are passed in via
      match_data['rejected_matches'] or do not end up part of a fit get output
      as single-match multitemporal_fit.RejectedMultitemporalFits. If false,
      they don't get output.

  Yields:
    Fits to the input matches.
  """
  matches, rejected_fits = process_multitemporal_match_inputs(
      match_data, config
  )
  if output_rejected_matches:
    yield from rejected_fits
  if not matches:
    return
  if len(matches) == 1:
    if config.allow_single_match_fits:
      yield multitemporal_fit.MultitemporalFit(
          matches[0].flight_id, tuple(matches), 0, 0, 0, config=config
      )
    elif output_rejected_matches:
      yield multitemporal_fit.RejectedMultitemporalFit(
          matches[0].flight_id,
          tuple(matches),
          rejection_reason=(
              multitemporal_fit.RejectionReason.SINGLE_FRAME_DISALLOWED
          ),
      )
    return

  # Sometimes we can tell apriori that the matches come from different physical
  # contrails. In that case, it's better to split them up and fit them
  # separately.
  contrail_ids = np.array(split_obviously_different_contrails(matches))
  for i in range(np.max(contrail_ids) + 1):
    candidate_mask = contrail_ids == i
    n_candidates = candidate_mask.sum()
    while n_candidates >= 2:
      model = ConSACRegressor(
          config=config,
          is_data_valid=is_data_subset_valid,
          max_trials=np.minimum(n_candidates * (n_candidates - 1), 5000),
      )
      try:
        model.fit(list(itertools.compress(matches, candidate_mask)))
      except NoFitsFoundError:
        break
      fit = make_fit_result(model.estimator_, model.inlier_matches_, config)
      yield fit

      # Remove the matches that were included in the fit and see if we should
      # try to fit the remaining matches.
      for m in fit.matches:
        candidate_mask[matches.index(m)] = False
      n_candidates = candidate_mask.sum()

    for no_fit_idx in np.nonzero(candidate_mask)[0]:
      if config.allow_single_match_fits:
        yield multitemporal_fit.MultitemporalFit(
            matches[no_fit_idx].flight_id,
            tuple([matches[no_fit_idx]]),
            0,
            0,
            0,
            config=config,
        )
      elif output_rejected_matches:
        yield multitemporal_fit.RejectedMultitemporalFit(
            matches[no_fit_idx].flight_id,
            tuple(
                [matches[no_fit_idx]],
            ),
            rejection_reason=multitemporal_fit.RejectionReason.NO_FIT,
        )


def key_fit_by_contrail(
    fit: multitemporal_fit.MultitemporalFit,
) -> Iterable[
    Tuple[matching_lib.LinearContrail, multitemporal_fit.MultitemporalFit]
]:
  for m in fit.matches:
    yield (m.contrail, fit)


def sort_most_important_fits(
    fits: Sequence[multitemporal_fit.MultitemporalFit],
) -> Sequence[multitemporal_fit.MultitemporalFit]:
  """Sorts multitemporal fits for a flight by importance.

  Sorts finite scores below `matching_lib.MATCH_SCORE_THRESHOLD` first, then by
  lowest fit score, with ties broken by `min_match_score`.
  `RejectedMultitemporalFit` instances have an artificially high fit score, so
  they naturally sort after valid fits.

  Args:
    fits: Multitemporal fits for a single flight.

  Returns:
    A sorted sequence of fits.
  """
  # Note that False sorts before True.
  return sorted(
      fits,
      key=lambda fit: (
          np.isnan(fit.score),  # put nans after finite values
          fit.score > matching_lib.MATCH_SCORE_THRESHOLD,
          fit.score,
          fit.min_match_score,
      ),
  )


class MultiFrameContrailMatcher:
  """Matches flights to contrails across multiple satellite frames.

  Attributes a contrail to a flight when contrail matches across multiple frames
  align with the expectation of linearly compounding wind error.

  Attributes:
    matcher: Performs single-frame matching.
    config: Configuration settings for multitemporal flight matching.
    counters: Counter tracking matching, rejection, and labeling metrics.
  """

  def __init__(
      self,
      contrail_matcher: matching_lib.SingleFrameContrailMatcher,
      config: multitemporal_fit.MultitemporalFitConfig = (
          multitemporal_fit.MultitemporalFitConfig()
      ),
  ):
    """Initializes the MultiFrameContrailMatcher."""
    self.matcher = contrail_matcher
    self.config = config
    self.counters: collections.Counter[str] = collections.Counter()

  def match_flights_to_contrails(
      self,
      flights_to_match: Iterable[flight.Flight],
      all_advected_flights: Iterable[flight.Flight],
      contrails: Iterable[geojson.Feature | matching_lib.LinearContrail],
  ) -> Mapping[str, Sequence[multitemporal_fit.MultitemporalFit]]:
    """Runs single-frame matching and multitemporal fitting across flights.

    Args:
      flights_to_match: Flights (advected or unadvected) whose multitemporal
        fits should be returned. Each flight must have a non-empty `flight_id`
        attribute.
      all_advected_flights: Single-frame advected flights (one per flight and
        satellite timestamp) used for single-frame matching and cross-flight
        rejection. Each non-empty flight must have a non-empty `flight_id`
        attribute and a uniform `advected_time` column.
      contrails: Candidate contrail detections to match against.

    Returns:
      A mapping from `flight_id` to its `MultitemporalFit` instances (ordered by
      `sort_most_important_fits`), containing an entry for every `flight_id`
      in `flights_to_match`.

    Raises:
      ValueError: If any flight is missing a non-empty `flight_id` attribute, or
        if any non-empty flight in `all_advected_flights` is missing a uniform
        `advected_time` column.
    """
    target_flight_ids = dict.fromkeys(
        self._get_flight_id(target_flight) for target_flight in flights_to_match
    )

    contrails_by_timestamp: dict[int, list[matching_lib.LinearContrail]] = (
        collections.defaultdict(list)
    )
    for contrail in contrails:
      if isinstance(contrail, geojson.Feature):
        contrail = matching_lib.convert_geojson(
            contrail, self.matcher.satellite_longitude
        )
      contrails_by_timestamp[contrail.timestamp].append(contrail)

    primitive_matches_per_flight: dict[
        str, list[matching_lib.ContrailMatchScore]
    ] = collections.defaultdict(list)

    # Run single-frame contrail matching per (flight, timestamp) and
    # group by flight.
    for advected_flight in all_advected_flights:
      if not advected_flight:
        continue
      flight_id = self._get_flight_id(advected_flight)
      satellite_timestamp = self._get_uniform_advected_timestamp_s(
          advected_flight
      )
      frame_contrails = contrails_by_timestamp.get(satellite_timestamp)
      if not frame_contrails:
        continue
      for match in self.matcher.match_to_contrails(
          frame_contrails,
          advected_flight,
          consider_better_matches=False,
          contrail_optimization_age_hrs=0.5,
      ):
        primitive_matches_per_flight[flight_id].append(match)

    # For each flight, form initial MultitemporalFits from its matches.
    initial_multitemporal_fits: list[multitemporal_fit.MultitemporalFit] = []
    for matches in primitive_matches_per_flight.values():
      for fit in multitemporal_match_fitting(
          {'matches': matches}, config=self.config
      ):
        self._log_fit_length(fit, source_label='initial')
        initial_multitemporal_fits.append(fit)

    # Group initial fits by contrail {contrail: list[MultitemporalFit]},
    # since a contrail can appear in multiple fits.
    fits_by_contrail: dict[
        matching_lib.LinearContrail,
        list[multitemporal_fit.MultitemporalFit],
    ] = collections.defaultdict(list)
    for fit in initial_multitemporal_fits:
      for contrail, keyed_fit in key_fit_by_contrail(fit):
        fits_by_contrail[contrail].append(keyed_fit)

    # Compare multiple fits to the same contrail and reject the less good ones.
    # Associate the rejected matches with their corresponding flight.
    rejected_matches_by_flight: dict[
        str, list[multitemporal_fit.RejectedMultitemporalFit]
    ] = collections.defaultdict(list)
    for contrail, fits in fits_by_contrail.items():
      for flight_id, rejected_fit in reject_matches(
          (contrail, fits), config=self.config
      ):
        self.counters[
            f'reject_matches/{rejected_fit.rejection_reason.name.lower()}'
        ] += 1
        self.counters['reject_matches/total_rejected_matches'] += 1
        rejected_matches_by_flight[flight_id].append(rejected_fit)

    # Rerun multitemporal fitting per flight, excluding rejected matches.
    fits_by_flight: dict[str, list[multitemporal_fit.MultitemporalFit]] = (
        collections.defaultdict(list)
    )
    for flight_id, matches in primitive_matches_per_flight.items():
      match_data = {
          'matches': matches,
          'rejected_matches': rejected_matches_by_flight.get(flight_id, ()),
      }
      for fit in multitemporal_match_fitting(
          match_data, output_rejected_matches=True, config=self.config
      ):
        self._log_fit_length(fit, source_label='final')
        fits_by_flight[fit.flight_id].append(fit)

    return {
        flight_id: self._select_fits_for_flight(
            fits_by_flight.get(flight_id, ())
        )
        for flight_id in target_flight_ids
    }

  @classmethod
  def _get_flight_id(cls, target_flight: flight.Flight) -> str:
    """Extracts and validates a non-empty flight_id string from a Flight."""
    flight_id = target_flight.attrs.get('flight_id')
    if flight_id is None or not str(flight_id):
      raise ValueError("Flight must have a non-empty 'flight_id' attribute.")
    return str(flight_id)

  @classmethod
  def _get_uniform_advected_timestamp_s(
      cls, advected_flight: flight.Flight
  ) -> int:
    """Returns the uniform advected timestamp of a Flight in Unix seconds."""
    if 'advected_time' not in advected_flight.data:
      raise ValueError(
          "Flight must contain an 'advected_time' column. Use the"
          ' advect_flight_to_time() helper method to generate an'
          " 'advected_time' column."
      )
    advected_times = advected_flight.data['advected_time']
    if not np.issubdtype(advected_times.dtype, np.datetime64):
      raise ValueError(
          "Advected flight 'advected_time' column must have datetime64 dtype,"
          f' got {advected_times.dtype}.'
      )
    unique_times = np.unique(advected_times)
    if unique_times.size != 1:
      raise ValueError(
          "Expected a single uniform 'advected_time' per flight, got "
          f'{unique_times.size} unique values.'
      )
    if np.isnat(unique_times[0]):
      raise ValueError('Advected flight times are NaT.')
    return int(unique_times[0].astype('datetime64[s]').astype(np.int64))

  def _select_fits_for_flight(
      self,
      fits: Sequence[multitemporal_fit.MultitemporalFit],
  ) -> Sequence[multitemporal_fit.MultitemporalFit]:
    """Orders multitemporal fits for a flight and updates counters."""
    self.counters['retrospective_geostationary/labeling'] += 1
    selected = sort_most_important_fits(fits)
    self.counters['retrospective_geostationary/matched flight'] += 1
    num_matches = sum(
        fit.score < matching_lib.MATCH_SCORE_THRESHOLD for fit in selected
    )
    self.counters[f'retrospective_geostationary/num_matches_{num_matches}'] += 1
    formed_contrail = num_matches > 0
    self.counters[f'retrospective_geostationary/labeled {formed_contrail}'] += 1
    return selected

  def _log_fit_length(
      self,
      fit: multitemporal_fit.MultitemporalFit,
      source_label: str,
  ) -> None:
    """Records the frame count of a non-rejected multitemporal fit."""
    if isinstance(fit, multitemporal_fit.RejectedMultitemporalFit):
      return
    # NOTE: This can report more frames than the number of advection steps in
    # cases where a contrail persists for >2 hours.
    self.counters[
        f'retrospective_geostationary/{source_label}_multitemporal_fits_with_'
        f'{fit.num_frames}_frames'
    ] += 1
