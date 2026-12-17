import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import Action
import collect_public_afterstate_menus as c


class PublicMenuTest(unittest.TestCase):
    def test_sampling_never_uses_two_positions_from_one_trajectory(self):
        r=dict(seed=1,seat=2,order=0,strict=False,slots={s:dict(step=3,families=["buy","bank","end"],menu_sha256="x")
               for s in ("3-4:bank","3-4:end")})
        _,selected=c.schedule({"fit":[r],"hold":[]})
        self.assertEqual(len(selected["fit"]),1)
        self.assertEqual(selected["fit"][0]["step"],3)

    def test_schedule_is_deterministic_when_input_reversed(self):
        rows=[dict(seed=i,seat=s,order=i%6,strict=regime,
                   slots={"3-4:bank": {"step":10,"families":["point","bank"],"menu_sha256":"x"}})
              for i in range(24) for s in range(4) for regime in (False,True)]
        _,a=c.schedule({"fit":rows})
        _,b=c.schedule({"fit":list(reversed(rows))})
        self.assertEqual(a,b)
        self.assertEqual(Counter(r["strict"] for r in a["fit"]),{True:10,False:10})
        self.assertEqual(len(set(r["seed"] for r in a["fit"] if r["strict"])),10)

    def test_mixed_menu_has_one_per_family_and_exact_anchor(self):
        city=Action("city",(1,))
        settlement=Action("settlement",(2,))
        bank=Action("bank",(0,1))
        end=Action("end")
        v=SimpleNamespace(phase="main",offer=None,scores=(3,4,5,7),seat=0,turn=14,
                          actions=(city,settlement,bank,end),hand_sizes=(5,6,7,8))
        bot=SimpleNamespace(score=lambda _v,a: {city:2,settlement:3,bank:1,end:0}[a])
        empty=(3,)+(0,)*(len(c.STATE)-1)
        with patch.object(c,"initial",return_value="root"),patch.object(c,"state",return_value=empty),patch.object(c,"pay"):
            p=c.menu(bot,v,city,17)
        self.assertEqual([a["move"][0] for a in p["actions"]],["city","bank","end"])
        self.assertTrue(all(len(a["x"])==len(c.FEATURES) for a in p["actions"]))
        self.assertEqual(p["band"],"3-4")

    def test_guaranteed_alternative_blocks_intervention(self):
        end=Action("end")
        buy=Action("buy")
        v=SimpleNamespace(phase="main",offer=None,scores=(5,6,7,8),seat=0,actions=(end,buy))
        self.assertIsNone(c.menu(SimpleNamespace(score=lambda _v,a: 100 if a==buy else 0),v,end,1))
