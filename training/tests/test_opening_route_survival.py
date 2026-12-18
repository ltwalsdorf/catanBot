from unittest import TestCase
import fit_opening_route_survival as job


class TestOpeningRouteSurvival(TestCase):
    def test_distances(self):
        self.assertEqual(job.DIST[0][0],0)
        for j in job.NEIGHBORS[0]:
            self.assertEqual(job.DIST[0][j],1)
            self.assertEqual(job.DIST[j][0],1)

    def test_fourth_seat_not_in_rival_forecast_fit(self):
        data=[dict(seed=12,seat=s,targets=[dict(rival=int(s<3))]) for s in range(4)]
        self.assertEqual(len(job.examples(data)),3)

    def test_calibration_follows_signal(self):
        data=[dict(seed=i,seat=1,targets=[dict(x=[1,float(i%2)],rival=i%2)]) for i in range(100)]
        w=job.fit(data,2)
        self.assertGreater(w[1],1)
        self.assertLess(w[1],10)
