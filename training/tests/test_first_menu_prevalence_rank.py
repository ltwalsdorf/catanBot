import unittest

import numpy as np

from train_first_menu_prevalence_rank import choose_directions, weights


class FirstMenuPrevalenceTests(unittest.TestCase):
    def test_common_floor_cannot_be_filled_by_other_market(self):
        cover={"0":{"boards":{"road>end":81,"bank>end":15,"bank>road":7}},
               "1":{"boards":{"road>end":72,"bank>end":10,"bank>road":5}}}
        self.assertEqual(choose_directions(cover),["road>end","bank>end"])

    def test_prevalence_weighting_preserves_equal_market_mass(self):
        rows=[{"strict":s,"position":{"direction":k}} for s in (False,True)
              for k in ("road>end","bank>end") for _ in range(2)]
        cover={"0":{"first":{"road>end":80,"bank>end":20}},
               "1":{"first":{"road>end":10,"bank>end":30}}}
        w=weights(rows,cover,True)
        np.testing.assert_allclose(w,[.2,.2,.05,.05,.0625,.0625,.1875,.1875])
        np.testing.assert_allclose(weights(rows,cover,False),[.125]*8)
