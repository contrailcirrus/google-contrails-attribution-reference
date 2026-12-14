from collections.abc import Mapping, Sequence
import itertools
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import numpy.typing as npt
import pandas as pd
from pycontrails.core import flight
from pycontrails.physics import units
import xarray as xr

from src.flight_matching import single_frame_matching as matching_lib
from src.flight_matching import multi_frame_matching as multitemporal_matching_lib
from src.flight_matching.utils import multitemporal_fit
from src.flight_matching.utils import projection


def _to_datetime64_s(timestamps_s: Sequence[int] | np.ndarray) -> np.ndarray:
  return np.asarray(timestamps_s, dtype=np.int64).astype('datetime64[s]')


def _make_flight(
    timestamps_s: Sequence[int] | np.ndarray,
    *,
    flight_id: str | None = 'id123',
    latitudes: Sequence[float] | np.ndarray | None = None,
    longitudes: Sequence[float] | np.ndarray | None = None,
    altitude_m: float | None = None,
    advected_timestamps_s: Sequence[int] | np.ndarray | None = None,
) -> flight.Flight:
  n_waypoints = len(timestamps_s)
  if altitude_m is None:
    altitude_m = float(units.pl_to_m(265.0))
  data: dict[str, npt.ArrayLike] = {
      'time': _to_datetime64_s(timestamps_s),
      'latitude': (
          np.asarray(latitudes, dtype=np.float64)
          if latitudes is not None
          else np.zeros(n_waypoints, dtype=np.float64)
      ),
      'longitude': (
          np.asarray(longitudes, dtype=np.float64)
          if longitudes is not None
          else np.zeros(n_waypoints, dtype=np.float64)
      ),
      'altitude': np.full(n_waypoints, altitude_m, dtype=np.float64),
  }
  if advected_timestamps_s is not None:
    data['advected_time'] = _to_datetime64_s(advected_timestamps_s)
  attrs: dict[str, object] = {}
  if flight_id is not None:
    attrs['flight_id'] = flight_id
  return flight.Flight(data=data, attrs=attrs)


def make_contrail_and_match_score(
    score=2,
    overlap_start_timestamp=1000,
    overlap_end_timestamp=2000,
    w_offset=7,
    age=0.5,
    altitude_m=None,
    flight_id='id123',
    contrail_timestamp=None,
):
  if contrail_timestamp is None:
    contrail_timestamp = int(3000 + age * 3600)
  return matching_lib.ContrailMatchScore(
      contrail=matching_lib.LinearContrail(
          lon1=1.0,
          lat1=0.0,
          lon2=1.0,
          lat2=0.0,
          timestamp=contrail_timestamp,
          altitude_m=altitude_m,
          satellite_longitude=-75.0,
      ),
      score=score,
      flight_id=flight_id,
      overlap_start_timestamp=overlap_start_timestamp,
      overlap_end_timestamp=overlap_end_timestamp,
      score_components=matching_lib.ScoreComponents(
          0, 0, 0, 0, 0, w_offset, 0, age
      ),
  )


class MultitemporalLabelingTest(parameterized.TestCase):

  def test_data_subset_valid_same_times(self):
    matches = [
        make_contrail_and_match_score(w_offset=7, age=0.5),
        make_contrail_and_match_score(w_offset=5, age=0.5),
    ]
    valid = multitemporal_matching_lib.is_data_subset_valid(
        matches, config=multitemporal_fit.MultitemporalFitConfig()
    )
    self.assertFalse(valid)

  def test_data_subset_valid_big_slope(self):
    matches = [
        make_contrail_and_match_score(w_offset=7, age=0.5),
        make_contrail_and_match_score(w_offset=5, age=0.6),
    ]
    valid = multitemporal_matching_lib.is_data_subset_valid(
        matches, config=multitemporal_fit.MultitemporalFitConfig()
    )
    self.assertFalse(valid)

  def test_data_subset_valid_no_parcel_overlap(self):
    matches = [
        make_contrail_and_match_score(
            w_offset=7,
            age=0.5,
            overlap_start_timestamp=1000,
            overlap_end_timestamp=2000,
        ),
        make_contrail_and_match_score(
            w_offset=5,
            age=0.7,
            overlap_start_timestamp=3000,
            overlap_end_timestamp=3500,
        ),
    ]
    valid = multitemporal_matching_lib.is_data_subset_valid(
        matches, config=multitemporal_fit.MultitemporalFitConfig()
    )
    self.assertFalse(valid)

  def test_data_subset_valid_big_age_gap(self):
    matches = [
        make_contrail_and_match_score(w_offset=7, age=0.1),
        make_contrail_and_match_score(w_offset=5, age=2.2),
    ]
    valid = multitemporal_matching_lib.is_data_subset_valid(
        matches, config=multitemporal_fit.MultitemporalFitConfig()
    )
    self.assertFalse(valid)

  def test_data_subset_valid_valid(self):
    matches = [
        make_contrail_and_match_score(w_offset=7, age=0.5),
        make_contrail_and_match_score(w_offset=5, age=0.7),
    ]
    valid = multitemporal_matching_lib.is_data_subset_valid(
        matches, config=multitemporal_fit.MultitemporalFitConfig()
    )
    self.assertTrue(valid)

  def test_consac_fits(self):
    matches = [
        make_contrail_and_match_score(
            score=2.731288936, w_offset=2.505571163, age=0.2452525253
        ),
        make_contrail_and_match_score(
            score=4.9573497908, w_offset=7.8014493826, age=0.403587963
        ),
        make_contrail_and_match_score(
            score=7.8806583192, w_offset=4.2390142186, age=0.620462963
        ),
    ]
    fits = list(
        multitemporal_matching_lib.multitemporal_match_fitting(
            {'matches': matches},
            config=multitemporal_fit.MultitemporalFitConfig(),
        )
    )
    self.assertLen(fits, 1)
    self.assertLen(fits[0].matches, 2)
    self.assertCountEqual(fits[0].matches, [matches[0], matches[2]])


class SelectMostImportantFitsTest(parameterized.TestCase):

  def _fit_with_score(
      self,
      score: float,
      min_match_score: float | None = None,
  ) -> multitemporal_fit.MultitemporalFit:
    if min_match_score is None:
      return multitemporal_fit.MultitemporalFit(
          matches=(
              make_contrail_and_match_score(
                  score=score, w_offset=2.505571163, age=0.2452525253
              ),
          ),
          flight_id='fit_id',
          slope=0,
          intercept=0,
          r_squared=0,
          rejection_reason=multitemporal_fit.RejectionReason.NOT_APPLICABLE,
          flight_causing_rejection='',
      )
    return multitemporal_fit.RejectedMultitemporalFit(
        matches=(
            make_contrail_and_match_score(
                score=min_match_score, w_offset=2.505571163, age=0.2452525253
            ),
        ),
        flight_id='fit_id',
        rejection_reason=multitemporal_fit.RejectionReason.BETTER_FIT_FOUND,
        flight_causing_rejection='other_flight',
    )

  def test_sort_most_important_fits(self):
    fit_low_score = self._fit_with_score(score=0.1)
    fit_high_score = self._fit_with_score(score=10.0)
    fit_rejected_low_primitive = self._fit_with_score(
        score=100.0, min_match_score=1.0
    )
    fit_rejected_high_primitive = self._fit_with_score(
        score=100.0, min_match_score=5.0
    )
    fit_nan_score = self._fit_with_score(score=np.nan)
    fits = [
        fit_nan_score,
        fit_rejected_high_primitive,
        fit_high_score,
        fit_low_score,
        fit_rejected_low_primitive,
    ]
    selected = multitemporal_matching_lib.sort_most_important_fits(fits)
    expected = [
        fit_low_score,
        fit_high_score,
        fit_rejected_low_primitive,
        fit_rejected_high_primitive,
        fit_nan_score,
    ]
    self.assertSequenceEqual(selected, expected)

  def make_flight(
      self,
      original_lats: Sequence[float],
      original_lngs: Sequence[float],
      original_timestamp: Sequence[int],
      d_lat: float,
      d_lng: float,
      flight_id: str,
      max_matching_hours: float = 2.0,
  ) -> tuple[flight.Flight, list[flight.Flight]]:
    n_waypoints = len(original_lats)
    n_steps = 11
    target_flight = _make_flight(
        original_timestamp,
        flight_id=flight_id,
        latitudes=original_lats,
        longitudes=original_lngs,
    )
    step_timestamps = [
        original_timestamp[-1] + 600 - (original_timestamp[-1] % 600) + i * 600
        for i in range(n_steps)
    ]
    advected_steps = [
        _make_flight(
            original_timestamp,
            flight_id=flight_id,
            latitudes=np.array(original_lats) + (i + 1) * d_lat,
            longitudes=np.array(original_lngs) + (i + 1) * d_lng,
            advected_timestamps_s=np.full(n_waypoints, step_timestamps[i]),
        )
        for i in range(n_steps)
        if step_timestamps[i] - original_timestamp[0]
        <= max_matching_hours * 3600
    ]
    return target_flight, advected_steps

  @parameterized.named_parameters(
      ('allow_single_match_fits', True), ('disallow_single_match_fits', False)
  )
  def test_end_to_end(self, allow_single_match_fits: bool):
    # Create 3 detections of the same contrail in successive frames, from 30 to
    # 60 minutes after formation.
    formation_lat1 = -3
    formation_lng1 = -76.5
    formation_lat2 = -3
    formation_lng2 = -76
    formation_timestamp = 29400
    lats_per_step = 1
    lngs_per_step = 0.5
    contrails = []
    for i in range(3, 6):
      contrails.append(
          matching_lib.LinearContrail(
              lon1=formation_lng1 + i * lngs_per_step,
              lat1=formation_lat1 + i * lats_per_step,
              lon2=formation_lng2 + i * lngs_per_step,
              lat2=formation_lat2 + i * lats_per_step,
              timestamp=formation_timestamp + i * 600,
              altitude_m=None,
              satellite_longitude=-75.0,
          )
      )

    # Create 7 flights, each with 5 parcels and 11 steps. Only the first one
    # should form a valid contrail match. Matches to the contrails will always
    # span the middle 3 parcels.
    degs_per_w_offset_km = np.rad2deg(1000.0 / projection.EARTH_RADIUS_M)
    n_parcels = 5

    flights: list[tuple[flight.Flight, list[flight.Flight]]] = []
    # Flight 1 matches all 3 contrails in steps 2, 3, 4 with w_offsets of 1.5,
    # 2, 2.5 (i.e. the fit intercept should be 0).
    original_latitude = [formation_lat1 for _ in range(n_parcels)]
    original_longitude = [
        formation_lng1 + 0.25 * (i - 1) for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + i * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step - 0.5 * degs_per_w_offset_km,
            d_lng=lngs_per_step,
            flight_id='id1',
        )
    )

    # Flight 2 doesn't match any of the contrails.
    original_latitude = [formation_lat1 for _ in range(n_parcels)]
    original_longitude = [
        formation_lng1 + 0.25 * (i + 20) for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + (i + 20) * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step - 0.5 * degs_per_w_offset_km,
            d_lng=lngs_per_step,
            flight_id='id2',
        )
    )

    # Flight 3 matches all 3 contrails in steps 2, 3, 4, but with w_offsets of
    # 6, 8, 10.
    original_latitude = [formation_lat1 for _ in range(n_parcels)]
    original_longitude = [
        formation_lng1 + 0.25 * (i - 1) for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + i * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step - 2 * degs_per_w_offset_km,
            d_lng=lngs_per_step,
            flight_id='id3',
        )
    )

    # Flight 4 matches all 3 contrails in steps 2, 3, 4, but with w_offsets of
    # 10, 10, 10.
    original_latitude = [
        formation_lat1 + 10 * degs_per_w_offset_km for _ in range(n_parcels)
    ]
    original_longitude = [
        formation_lng1 + 0.25 * (i - 1) for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + i * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step,
            d_lng=lngs_per_step,
            flight_id='id4',
        )
    )

    # Flight 5 matches all 3 contrails in steps 2, 3, 4, but with w_offsets of
    # -0.5, 0, 0.5.
    original_latitude = [
        formation_lat1 - 2 * degs_per_w_offset_km for _ in range(n_parcels)
    ]
    original_longitude = [
        formation_lng1 + 0.25 * (i - 1) for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + i * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step - 0.5 * degs_per_w_offset_km,
            d_lng=lngs_per_step,
            flight_id='id5',
        )
    )
    # Flight 6 matches contrails 2 and 3 in steps 0, 1, with w_offsets of 0 for
    # both.
    original_latitude = [
        formation_lat1 + 3 * lats_per_step for _ in range(n_parcels)
    ]
    original_longitude = [
        formation_lng1 + 3 * lngs_per_step + 0.25 * (i - 1)
        for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp + 3 * 600 + i * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step,
            d_lng=lngs_per_step,
            flight_id='id6',
        )
    )
    # Flight 7 matches contrail 1 in step 10 with w_offsets of 0 for all.
    # If allow_single_match_fits is True then this should still get rejected by
    # the multiframe fits.
    original_latitude = [
        formation_lat1 - 8 * lats_per_step for _ in range(n_parcels)
    ]
    original_longitude = [
        formation_lng1 - 8 * lngs_per_step + 0.15 * (i - 1) + 0.1
        for i in range(n_parcels)
    ]
    original_timestamp = [
        formation_timestamp - 8 * 600 + (i - 2) * 60 for i in range(n_parcels)
    ]
    flights.append(
        self.make_flight(
            original_latitude,
            original_longitude,
            original_timestamp,
            d_lat=lats_per_step,
            d_lng=lngs_per_step,
            flight_id='id7',
        )
    )

    flights_to_match = [fl for fl, _ in flights]
    all_advected_flights = list(
        itertools.chain.from_iterable(steps for _, steps in flights)
    )

    # Sanity check that we got reasonable advection timestamps. They should all
    # be divisible by 600.
    for step_flight in all_advected_flights:
      advected_s = (
          step_flight.data['advected_time']
          .astype('datetime64[s]')
          .astype(np.int64)
      )
      np.testing.assert_array_equal(
          np.mod(advected_s, 600),
          np.zeros_like(advected_s),
          err_msg=(
              'Invalid timestamps found in'
              f' {step_flight.attrs["flight_id"]}: {advected_s}'
          ),
      )

    expected_per_flight = {
        'id1': (True, 3, '299a67a39708'),
        'id2': (False, 0, ''),
        'id3': (False, 3, '854cc3c9afa7'),
        'id4': (False, 3, 'e1291cdc318b'),
        'id5': (False, 3, '39e919b2a444'),
        'id6': (False, 2, '247dc815f3b2'),
        'id7': (False, 1, 'e56378100300'),
    }

    labeler = multitemporal_matching_lib.MultiFrameContrailMatcher(
        matching_lib.SingleFrameContrailMatcher(
            satellite_longitude=-75.0,
            satellite_altitude_km=35786.023,
        ),
        config=multitemporal_fit.MultitemporalFitConfig(
            allow_single_match_fits=allow_single_match_fits,
        ),
    )
    results = labeler.match_flights_to_contrails(
        flights_to_match, all_advected_flights, contrails
    )
    num_flights = len(flights)
    self.assertEqual(list(results.keys()), list(expected_per_flight.keys()))
    for flight_id, (
        expected_formed_contrail,
        expected_primitive_matches,
        expected_fit_id,
    ) in expected_per_flight.items():
      fits = results[flight_id]
      logging.info('flight %s fits: %s', flight_id, fits)
      num_primitive_matches = sum(len(fit.matches) for fit in fits)
      self.assertEqual(
          num_primitive_matches,
          expected_primitive_matches,
          msg=(
              f'Expected flight {flight_id} to have'
              f' {expected_primitive_matches} primitive matches but it had'
              f' {num_primitive_matches}: {fits}'
          ),
      )
      formed_contrail = any(
          fit.score < matching_lib.MATCH_SCORE_THRESHOLD for fit in fits
      )
      self.assertEqual(
          formed_contrail,
          expected_formed_contrail,
          msg=(
              f'Expected flight {flight_id} to have formed_contrail'
              f' {expected_formed_contrail}: {fits}'
          ),
      )
      first_fit_id = fits[0].id if fits else ''
      self.assertEqual(
          first_fit_id,
          expected_fit_id,
          msg=(
              f'Expected first fit of flight {flight_id} to have'
              f' multitemporal_fit_id "{expected_fit_id}" but it had'
              f' "{first_fit_id}": {fits}'
          ),
      )
    self.assertEqual(
        labeler.counters['retrospective_geostationary/labeling'],
        num_flights,
    )
    self.assertEqual(
        labeler.counters['retrospective_geostationary/matched flight'],
        num_flights,
    )
    self.assertGreater(
        labeler.counters['reject_matches/total_rejected_matches'], 0
    )
    self.assertGreater(labeler.counters['reject_matches/better_fit_found'], 0)
    logging.info('Counters: %s', labeler.counters)


class MultiFrameContrailMatcherTest(parameterized.TestCase):

  def _make_labeler(
      self,
      *,
      matches: Sequence[matching_lib.ContrailMatchScore] = (),
      allow_single_match_fits: bool = False,
  ) -> tuple[
      mock.MagicMock, multitemporal_matching_lib.MultiFrameContrailMatcher
  ]:
    matcher = mock.create_autospec(
        matching_lib.SingleFrameContrailMatcher, instance=True
    )
    matcher.match_to_contrails.return_value = list(matches)
    labeler = multitemporal_matching_lib.MultiFrameContrailMatcher(
        matcher,
        config=multitemporal_fit.MultitemporalFitConfig(
            allow_single_match_fits=allow_single_match_fits
        ),
    )
    return matcher, labeler

  @parameterized.named_parameters(
      dict(
          testcase_name='rejected_single_match_not_logged',
          allow_single_match_fits=False,
          expected_counters={},
      ),
      dict(
          testcase_name='accepted_single_match_logged',
          allow_single_match_fits=True,
          expected_counters={
              (
                  'retrospective_geostationary/'
                  'initial_multitemporal_fits_with_1_frames'
              ): 1,
              (
                  'retrospective_geostationary/'
                  'final_multitemporal_fits_with_1_frames'
              ): 1,
          },
      ),
  )
  def test_log_fit_length_skips_rejected_fits(
      self,
      allow_single_match_fits: bool,
      expected_counters: Mapping[str, int],
  ):
    match = make_contrail_and_match_score()
    _, labeler = self._make_labeler(
        matches=[match], allow_single_match_fits=allow_single_match_fits
    )
    advected_flight = _make_flight(
        [match.overlap_start_timestamp],
        flight_id=match.flight_id,
        advected_timestamps_s=[match.contrail.timestamp],
    )

    labeler.match_flights_to_contrails(
        flights_to_match=[],
        all_advected_flights=[advected_flight],
        contrails=[match.contrail],
    )

    self.assertDictEqual(dict(labeler.counters), dict(expected_counters))

  @parameterized.named_parameters(
      dict(testcase_name='finite_altitude', altitude_m=10500.0),
      dict(testcase_name='missing_altitude', altitude_m=None),
  )
  def test_match_flights_to_contrails_preserves_contrail_altitude(
      self,
      altitude_m: float | None,
  ):
    match = make_contrail_and_match_score(
        overlap_start_timestamp=1000,
        overlap_end_timestamp=1060,
        altitude_m=altitude_m,
    )
    _, labeler = self._make_labeler(
        matches=[match], allow_single_match_fits=True
    )
    target_flight = _make_flight(
        [1000, 1060],
        flight_id=match.flight_id,
        latitudes=[0.0, 0.0],
        longitudes=[0.0, 0.1],
    )
    advected_flight = _make_flight(
        [1000],
        flight_id=match.flight_id,
        advected_timestamps_s=[match.contrail.timestamp],
    )

    results = labeler.match_flights_to_contrails(
        flights_to_match=[target_flight],
        all_advected_flights=[advected_flight],
        contrails=[match.contrail],
    )

    self.assertEqual(list(results.keys()), [match.flight_id])
    fits = results[match.flight_id]
    self.assertLen(fits, 1)
    self.assertLess(fits[0].score, matching_lib.MATCH_SCORE_THRESHOLD)
    self.assertEqual(fits[0].matches[0].contrail.altitude_m, altitude_m)

  @parameterized.named_parameters(
      dict(testcase_name='unadvected_flight', advected_timestamps_s=None),
      dict(testcase_name='advected_flight', advected_timestamps_s=[4800, 4800]),
  )
  def test_match_flights_to_contrails_accepts_advected_or_unadvected_flights(
      self,
      advected_timestamps_s: Sequence[int] | None,
  ):
    match = make_contrail_and_match_score(
        overlap_start_timestamp=1000,
        overlap_end_timestamp=1060,
    )
    _, labeler = self._make_labeler(
        matches=[match], allow_single_match_fits=True
    )
    target_flight = _make_flight(
        [1000, 1060],
        flight_id=match.flight_id,
        advected_timestamps_s=advected_timestamps_s,
    )
    advected_flight = _make_flight(
        [1000, 1060],
        flight_id=match.flight_id,
        advected_timestamps_s=[
            match.contrail.timestamp,
            match.contrail.timestamp,
        ],
    )

    results = labeler.match_flights_to_contrails(
        flights_to_match=[target_flight],
        all_advected_flights=[advected_flight],
        contrails=[match.contrail],
    )

    self.assertEqual(list(results.keys()), [match.flight_id])
    self.assertLen(results[match.flight_id], 1)
    self.assertLess(
        results[match.flight_id][0].score, matching_lib.MATCH_SCORE_THRESHOLD
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_advected_time',
          flight_id='id123',
          advected_time=None,
          expected_error="contain an 'advected_time' column",
      ),
      dict(
          testcase_name='non_datetime_advected_time',
          flight_id='id123',
          advected_time=np.array([4800, 4800], dtype=np.int64),
          expected_error='datetime64 dtype',
      ),
      dict(
          testcase_name='non_uniform_advected_time',
          flight_id='id123',
          advected_time=_to_datetime64_s([4800, 5400]),
          expected_error="single uniform 'advected_time'",
      ),
      dict(
          testcase_name='all_nat_advected_time',
          flight_id='id123',
          advected_time=np.array(['NaT', 'NaT'], dtype='datetime64[s]'),
          expected_error='NaT',
      ),
      dict(
          testcase_name='missing_flight_id',
          flight_id=None,
          advected_time=_to_datetime64_s([4800, 4800]),
          expected_error="non-empty 'flight_id'",
      ),
      dict(
          testcase_name='empty_flight_id',
          flight_id='',
          advected_time=_to_datetime64_s([4800, 4800]),
          expected_error="non-empty 'flight_id'",
      ),
  )
  def test_match_flights_to_contrails_invalid_advected_flight_raises(
      self,
      flight_id: str | None,
      advected_time: np.ndarray | None,
      expected_error: str,
  ):
    _, labeler = self._make_labeler()
    advected_flight = _make_flight([1000, 1060], flight_id=flight_id)
    if advected_time is not None:
      advected_flight.data['advected_time'] = advected_time

    with self.assertRaisesRegex(ValueError, expected_error):
      labeler.match_flights_to_contrails(
          flights_to_match=[],
          all_advected_flights=[advected_flight],
          contrails=[],
      )

  @parameterized.named_parameters(
      dict(testcase_name='missing_flight_id', flight_id=None),
      dict(testcase_name='empty_flight_id', flight_id=''),
  )
  def test_match_flights_to_contrails_invalid_flight_to_match_id_raises(
      self,
      flight_id: str | None,
  ):
    _, labeler = self._make_labeler()
    target_flight = _make_flight([1000, 1060], flight_id=flight_id)

    with self.assertRaisesRegex(ValueError, "non-empty 'flight_id'"):
      labeler.match_flights_to_contrails(
          flights_to_match=[target_flight],
          all_advected_flights=[],
          contrails=[],
      )

  def test_match_flights_to_contrails_handles_empty_flights(self):
    matcher, labeler = self._make_labeler()
    empty_advected = _make_flight([], flight_id=None)
    empty_target = _make_flight([], flight_id='id123')

    results = labeler.match_flights_to_contrails(
        flights_to_match=[empty_target],
        all_advected_flights=[empty_advected],
        contrails=[],
    )

    matcher.match_to_contrails.assert_not_called()
    self.assertEqual(dict(results), {'id123': []})

  def test_match_flights_to_contrails_filters_results_and_keeps_cross_flight_rejection(
      self,
  ):
    match_winner = make_contrail_and_match_score(
        score=0.5,
        overlap_start_timestamp=1000,
        overlap_end_timestamp=1060,
        age=0.5,
        flight_id='winner',
    )
    match_loser = make_contrail_and_match_score(
        score=2.5,
        overlap_start_timestamp=1000,
        overlap_end_timestamp=1060,
        age=0.5,
        flight_id='loser',
    )
    matcher, labeler = self._make_labeler(allow_single_match_fits=True)
    matcher.match_to_contrails.side_effect = lambda contrails, fl, **_: (
        [match_winner] if fl.attrs['flight_id'] == 'winner' else [match_loser]
    )
    flight_loser = _make_flight([1000, 1060], flight_id='loser')
    all_advected_flights = [
        _make_flight(
            [1000, 1060],
            flight_id='winner',
            advected_timestamps_s=[
                match_winner.contrail.timestamp,
                match_winner.contrail.timestamp,
            ],
        ),
        _make_flight(
            [1000, 1060],
            flight_id='loser',
            advected_timestamps_s=[
                match_loser.contrail.timestamp,
                match_loser.contrail.timestamp,
            ],
        ),
    ]

    results = labeler.match_flights_to_contrails(
        flights_to_match=[flight_loser],
        all_advected_flights=all_advected_flights,
        contrails=[match_winner.contrail],
    )

    self.assertEqual(list(results.keys()), ['loser'])
    self.assertLen(results['loser'], 1)
    rejected_fit = results['loser'][0]
    self.assertIsInstance(
        rejected_fit, multitemporal_fit.RejectedMultitemporalFit
    )
    self.assertEqual(rejected_fit.flight_causing_rejection, 'winner')

  def test_match_flights_to_contrails_deduplicates_flight_ids_preserving_order(
      self,
  ):
    _, labeler = self._make_labeler()
    flight_a1 = _make_flight([1000, 1060], flight_id='flight_a')
    flight_b = _make_flight([1000, 1060], flight_id='flight_b')
    flight_a2 = _make_flight([2000, 2060], flight_id='flight_a')

    results = labeler.match_flights_to_contrails(
        flights_to_match=[flight_a1, flight_b, flight_a2],
        all_advected_flights=[],
        contrails=[],
    )

    self.assertEqual(list(results.keys()), ['flight_a', 'flight_b'])
    self.assertEmpty(results['flight_a'])
    self.assertEmpty(results['flight_b'])

  @parameterized.named_parameters(
      dict(testcase_name='minute_10', target_time_str='2023-01-01T00:10:00Z'),
      dict(testcase_name='minute_20', target_time_str='2023-01-01T00:20:00Z'),
      dict(testcase_name='minute_50', target_time_str='2023-01-01T00:50:00Z'),
  )
  def test_match_flights_to_contrails_matches_advect_flight_to_time_output(
      self, target_time_str: str
  ):
    target_time = pd.Timestamp(target_time_str)
    target_timestamp_s = int(target_time.timestamp())
    times = pd.date_range('2023-01-01', periods=2, freq='h')
    weather = xr.Dataset(
        data_vars={
            'u': (
                ('time', 'level', 'latitude', 'longitude'),
                np.zeros((2, 2, 2, 2)),
            ),
            'v': (
                ('time', 'level', 'latitude', 'longitude'),
                np.zeros((2, 2, 2, 2)),
            ),
            'w': (
                ('time', 'level', 'latitude', 'longitude'),
                np.zeros((2, 2, 2, 2)),
            ),
            't': (
                ('time', 'level', 'latitude', 'longitude'),
                np.full((2, 2, 2, 2), 220.0),
            ),
        },
        coords={
            'time': times,
            'level': [200.0, 250.0],
            'latitude': [0.0, 1.0],
            'longitude': [0.0, 1.0],
        },
    )
    unadvected_flight = flight.Flight(
        data={
            'time': pd.to_datetime([
                '2023-01-01 00:00:00',
                '2023-01-01 00:05:00',
            ]),
            'latitude': [0.2, 0.4],
            'longitude': [0.2, 0.4],
            'level': [225.0, 225.0],
        },
        attrs={'flight_id': 'id123'},
    )
    advected_flight = matching_lib.advect_flight_to_time(
        unadvected_flight, target_time, weather
    )
    match = make_contrail_and_match_score(
        overlap_start_timestamp=int(
            pd.Timestamp('2023-01-01T00:00:00Z').timestamp()
        ),
        overlap_end_timestamp=int(
            pd.Timestamp('2023-01-01T00:05:00Z').timestamp()
        ),
        contrail_timestamp=target_timestamp_s,
    )
    matcher, labeler = self._make_labeler(
        matches=[match], allow_single_match_fits=True
    )

    results = labeler.match_flights_to_contrails(
        flights_to_match=[unadvected_flight],
        all_advected_flights=[advected_flight],
        contrails=[match.contrail],
    )

    matcher.match_to_contrails.assert_called_once()
    self.assertEqual(list(results.keys()), ['id123'])
    self.assertLen(results['id123'], 1)
    self.assertEqual(
        results['id123'][0].matches[0].contrail.timestamp, target_timestamp_s
    )


if __name__ == '__main__':
  absltest.main()
