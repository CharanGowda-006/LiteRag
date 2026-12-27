import tempfile
import unittest
from pathlib import Path
import numpy as np
from mtqa.data import Graph, load_split, normalize
from mtqa.model import Index, Env, Policy, rollout, STOP, EXPAND
from mtqa.run import entity_metrics, samples

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name)
        (self.p/"kb").write_text("Film|directed_by|Jane\nFilm|starred_actors|Bob\nOther|directed_by|Jane\nFilm|release_year|2000\n", encoding="utf-8")
        self.g = Graph(self.p/"kb")
        self.idx = Index(self.g)

    def tearDown(self):
        self.tmp.cleanup()

    def test_adapter(self):
        (self.p/"train.csv").write_text('Question,Answer,Context\nWho directed [Film]?,Jane|Bob,context\nWho directed [Film]?,Jane|Bob,context\nbad,,x\n', encoding="utf-8")
        rows, c = load_split(self.p/"train.csv")
        self.assertEqual((len(rows),c["duplicates"],c["malformed"]),(1,1,1))
        self.assertEqual(rows[0]["answers"],["Jane","Bob"])
        self.assertEqual(rows[0]["topic"],"Film")
        (self.p/"dev.csv").write_text('Question,Answer,Context\nWho is [Jane]?,Film,context\n', encoding="utf-8")
        dev,_=load_split(self.p/"dev.csv")
        self.assertTrue(rows[0]["id"].startswith("train:"))
        self.assertTrue(dev[0]["id"].startswith("dev:"))

    def test_graph_link(self):
        self.assertEqual(len(self.g.edges),4)
        self.assertEqual(self.g.link("Who directed Film?","Film"),[self.g.index[normalize("Film")]])
        self.assertEqual(self.g.link("no match", "unknown"),[])

    def test_traversal_and_reward(self):
        q=self.idx.query("who directed Film")
        seed=self.g.link("Film","Film")
        gold=self.g.answer_ids(["Jane"])
        env=Env(self.idx,max_steps=2,cost=.1)
        f=env.reset(q,seed,gold)
        self.assertEqual(f.shape,(8,))
        self.assertEqual(env.coverage(),1.)
        _,r,done=env.step(EXPAND)
        self.assertAlmostEqual(r,-.1)
        self.assertLessEqual(env.steps,2)
        _,r,done=env.step(STOP)
        self.assertEqual((r,done),(0.,True))

    def test_ranking_metrics(self):
        q=self.idx.query("Film directed by Jane")
        ids=self.idx.dense(q,2)
        self.assertEqual(len(ids),2)
        self.assertEqual(entity_metrics(self.g,ids,self.g.answer_ids(["Jane"])),(1.,1.))
        self.assertEqual(entity_metrics(self.g,ids,set()),(None,None))

    def test_reproducible_policy(self):
        q=self.idx.query("Film")
        seed=self.g.link("Film","Film")
        def run():
            p=Policy()
            rng=np.random.default_rng(7)
            env=Env(self.idx)
            for _ in range(5):
                tr=rollout(env,q,seed,lambda f:p.act(f,rng),self.g.answer_ids(["Jane"]))
                p.update([(f,a,r,p.prob(f)) for f,a,r,_ in tr])
            return p
        a,b=run(),run()
        np.testing.assert_array_equal(a.w,b.w)
        a.save(self.p/"policy.npz")
        np.testing.assert_array_equal(a.w,Policy.load(self.p/"policy.npz").w)


    def test_multihop_and_reward(self):
        (self.p/"chain").write_text("A|directed_by|B\nB|directed_by|C\nC|directed_by|D\n",encoding="utf-8")
        g=Graph(self.p/"chain")
        idx=Index(g)
        env=Env(idx,max_steps=4,cost=.1)
        q=idx.query("D")
        seeds=g.link("A","A")
        gold=g.answer_ids(["D"])
        f=env.reset(q,seeds,gold)
        f_without_gold=env.reset(q,seeds)
        np.testing.assert_array_equal(f,f_without_gold)
        env.reset(q,seeds,gold)
        _,r1,_=env.step(EXPAND)
        _,r2,_=env.step(EXPAND)
        self.assertAlmostEqual(r1,-.1)
        self.assertAlmostEqual(r2,.9)
        self.assertEqual(env.coverage(),1.)

    def test_literal_terminal(self):
        q=self.idx.query("2000 Film")
        env=Env(self.idx)
        env.reset(q,self.g.link("Film","Film"))
        self.assertNotIn(self.g.index[normalize("2000")],env.frontier)

if __name__ == "__main__":
    unittest.main()
