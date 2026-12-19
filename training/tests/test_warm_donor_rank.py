from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action
import train_warm_donor_rank as job


class WarmDonorTest(TestCase):
    def test_restore_only_at_own_unlocked_roll_and_only_once(self):
        view=SimpleNamespace(turn=12,seat=0,phase="roll",offer=None)
        sim=object()
        bot=SimpleNamespace(cert_queue=[])
        with patch.object(job,"switch") as switch, patch.object(job.lineup,"policy",return_value="exact"), patch.object(job.lineup,"_INCUMBENT",{},create=True):
            self.assertFalse(job.warm(sim,bot,view,1,"diverse",False))
            view.turn=8
            self.assertFalse(job.warm(sim,bot,view,0,"diverse",False))
            view.turn=12
            view.phase="main"
            self.assertFalse(job.warm(sim,bot,view,0,"diverse",False))
            view.phase="roll"
            self.assertTrue(job.warm(sim,bot,view,0,"diverse",False))
            self.assertTrue(job.warm(sim,bot,view,0,"diverse",True))
            switch.assert_called_once_with(bot,"exact")

    def test_menu_excludes_state_before_restored_collection_window(self):
        bot=object()
        v=SimpleNamespace(turn=15)
        self.assertIsNone(job.menu(bot,v,Action("road",(0,)),0))
