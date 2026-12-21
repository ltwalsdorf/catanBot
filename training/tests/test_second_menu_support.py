import unittest

from train_second_menu_support import FLOOR, jobs, report


def row(seed,nexts,strict=False):
    return dict(seed=seed,strict=strict,position=dict(direction="road>end"),
                next=[dict(status="menu",position=dict(direction=x)) if x else
                      dict(status="window") for x in nexts])


class SecondMenuSupportTests(unittest.TestCase):
    def test_both_arms_required_and_unique_boards_counted(self):
        matched=[row(i,("end>bank","end>bank")) for i in range(FLOOR-1)]
        unmatched=[row(100+i,("end>bank",None)) for i in range(FLOOR)]
        data=report(matched+matched+unmatched)["0"]
        self.assertEqual(data["common_supported"],[])
        self.assertEqual(data["next_directions"][0]["end>bank"],FLOOR*3-2)
        extra=row(FLOOR,("end>bank","end>bank"))
        data=report(matched+[extra]+unmatched)["0"]
        self.assertEqual(data["common_supported"],["road>end/end>bank"])
        self.assertEqual(report(matched+[extra])["1"]["common_supported"],[])

    def test_folds_are_disjoint_and_have_four_seats_per_market(self):
        fit,held=jobs("fit"),jobs("hold")
        self.assertFalse({r[0] for r in fit}&{r[0] for r in held})
        for rows in (fit,held):
            seed,order,*_=rows[0]
            self.assertEqual({(p,s) for i,o,p,s in rows if i==seed and o==order},
                             {(p,s) for p in range(4) for s in (False,True)})
