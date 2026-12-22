# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2026 Caleb Buahin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""2D rainfall factories on the real engine (HydroCouple/openswmm.engine#411)."""

from __future__ import annotations

import unittest

import numpy as np
from openswmm.engine import catalog

from openswmm_gymnasium.spaces import RegionRainfallFactor, SurfaceRainfall
from openswmm_gymnasium.spec import registry
from tests.unit._base import _DATA_DIR, BaseEngineTest

RATE = 1.0e-5  # m/s, 36 mm/h

REGIONS = """
[RAINGAGES]
RG  INTENSITY  0:01  1.0  TIMESERIES  RAIN

[TIMESERIES]
RAIN  0:00  36.0
RAIN  1:00  36.0

[2D_RAINFALL]
WEST  RG  1.0
"""


@unittest.skipUnless(
    "surface2d.rainfall_tags" in catalog.targets(), "engine without 2D rainfall regions"
)
class TestSurfaceRainfall(BaseEngineTest):
    def adapter(self, regions: bool = False):
        text = (_DATA_DIR / "minimal_2d.inp").read_text(encoding="utf-8")
        if regions:
            text = text.replace("0     1   2   0.03", "0     1   2   0.03   WEST") + REGIONS
        inp = self.tmp_path / "surface.inp"
        inp.write_text(text, encoding="utf-8")
        adapter = self.make_adapter(open=False, inp=inp)
        adapter.open()
        return adapter

    def test_forces_only_the_listed_cell_until_the_next_step(self):
        adapter = self.adapter()
        adapter.initialize()
        adapter.start()
        factory = SurfaceRainfall([1], max_rate=2 * RATE)
        with self.assertRaises(RuntimeError):
            factory.apply(adapter, np.array([RATE]))
        factory.bind(adapter)
        for rate, applied in ((RATE, RATE), (5 * RATE, 2 * RATE)):  # the second is clipped
            factory.apply(adapter, np.array([rate]))
            for _ in range(3):
                adapter.step()
            rain = [adapter.call("surface2d.get_rainfall", i) for i in (0, 1)]
            np.testing.assert_allclose(rain, [0.0, applied], rtol=1e-6)

    def test_refuses_bad_cells(self):
        for cells, rate in (([], RATE), ([1, 1], RATE), ([-1], RATE), ([0], 0.0)):
            with self.assertRaises(ValueError):
                SurfaceRainfall(cells, rate)
        adapter = self.adapter()
        adapter.initialize()
        with self.assertRaisesRegex(ValueError, "cell 2"):
            SurfaceRainfall([2], RATE).bind(adapter)

    def test_region_factor_scales_the_gage(self):
        adapter = self.adapter(regions=True)
        factory = registry.construct_kind(
            "design_factory", "region_rainfall_factor", {"tags": ["WEST"], "low": 0.5, "high": 2.0}
        )
        self.assertIsInstance(factory, RegionRainfallFactor)
        factory.bind(adapter)
        factory.apply(adapter, np.array([1.5]))
        row = adapter.solver.surface2d.rainfall_tags["WEST"]
        self.assertEqual((row.gage, row.factor), (0, 1.5))
        adapter.initialize()
        adapter.start()
        for _ in range(3):
            adapter.step()
        self.assertAlmostEqual(adapter.call("surface2d.get_rainfall", 0), 1.5 * RATE, delta=1e-10)

    def test_region_factor_refuses_an_unknown_tag(self):
        with self.assertRaisesRegex(ValueError, "EAST"):
            RegionRainfallFactor(["EAST"], 0.0, 1.0).bind(self.adapter(regions=True))
        with self.assertRaises(ValueError):
            RegionRainfallFactor(["WEST"], -0.1, 1.0)


if __name__ == "__main__":
    unittest.main()
