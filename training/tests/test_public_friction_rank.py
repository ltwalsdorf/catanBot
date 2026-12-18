import unittest
from simulator import Event, Offer, bundle
import training
import train_public_friction_rank as t


class PublicFrictionTest(unittest.TestCase):
    def e(self,k,*args,viewers=None):
        return Event(k,args,viewers)

    def test_broadcast_answers_use_real_responder_and_no_hidden_events(self):
        o=Offer(0,1,bundle([0]),bundle([1,2]))
        events=[self.e("offer",o),self.e("reject",1),self.e("accept",2),
                self.e("accept",3,viewers=(3,))]
        self.assertEqual(t.friction(events,0),[0,0,2,1])
        self.assertEqual(t.friction(events,1),[0,0,1,1])

    def test_counter_confirmation_uses_active_player_not_counter_maker(self):
        o=Offer(0,1,bundle([0,0]),bundle([1]))
        c=Offer(1,0,bundle([1]),bundle([0,0]))
        events=[self.e("offer",o),self.e("counter",c),self.e("accept",0),self.e("trade",c)]
        self.assertEqual(t.friction(events,1),[0,0,2,2])
        self.assertEqual(t.friction(events,0),[1,0,0,0])

    def test_observation_window_forgets_older_than_24_turns(self):
        o=Offer(0,1,bundle([0]),bundle([1]))
        history=[self.e("offer",o),self.e("reject",1)]
        self.assertEqual(t.friction(history+[self.e("turn",0)]*24,0),[1,0,0,0])
        self.assertEqual(t.friction(history+[self.e("turn",0)]*25,0),[0,0,0,0])

    def test_shuffle_never_uses_another_move_family(self):
        rows=[dict(seed=i,seat=0,strict=False,direction=d,position=dict(history=[i,0,0,0]))
              for i,d in enumerate(("road>end","road>end","buy>end","buy>end"))]
        self.assertEqual([h[0] for h in t.permute(rows)],[1,0,3,2])
