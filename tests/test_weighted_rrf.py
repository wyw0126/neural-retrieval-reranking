import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from scripts.evaluation.replay_weighted_rrf import weighted_rrf, quota_fusion, evaluate, summarize, load_cache


class WeightedRRFTests(unittest.TestCase):
    def test_endpoints_and_equal(self):
        d,s=[1,2,3],[4,2,5]
        self.assertEqual(weighted_rrf(d,s,3,0),s)
        self.assertEqual(weighted_rrf(d,s,3,1),d)
        self.assertEqual(weighted_rrf(d,s,3,.5),[2,1,4])
        self.assertEqual(weighted_rrf(d,s,3,.95),[2,1,3])
        self.assertEqual(weighted_rrf(d,[],3,0),[])
        with self.assertRaises(ValueError):
            weighted_rrf(d,s,3,1.1)

    def test_quota_backfill_and_overlap(self):
        dense=[1,2,3,4,5]
        sparse=[2,6,5,7,7]
        self.assertEqual(quota_fusion(dense,sparse,5,0),dense)
        self.assertEqual(quota_fusion(dense,sparse,5,1),[1,2,3,4,6])
        self.assertEqual(quota_fusion(dense,sparse,5,4),[1,2,3,6,7])
        self.assertEqual(quota_fusion(dense,[],5,3),dense)
        with self.assertRaises(ValueError):
            quota_fusion(dense,sparse,5,6)

    def test_threshold_and_quota_metrics(self):
        dense=list(range(100))
        sparse=list(range(100,200))
        self.assertEqual(set(weighted_rrf(dense,sparse,100,.725)),set(dense))
        rows=[{"case_id":"a","rankings":{"dense":{"ids":dense},"bm25":{"ids":sparse}}}]
        cases={"a":{"case_id":"a","query":"q","gold_passage_ids":[100]}}
        r=summarize(evaluate(rows,cases,100,[.725],lambda q,ids:ids[-10:],quotas=[5]))
        self.assertEqual(r["0.725"]["bm25_only_count"],0)
        self.assertEqual(r["quota_5"]["bm25_only_count"],5)
        self.assertEqual(r["quota_5"]["rescued_gold_total"],1)
        self.assertNotIn("ndcg_at_10",r["quota_5"])
        self.assertEqual(r["quota_5"]["rerank"]["recall_at_10"],1)

    def test_counts(self):
        rows=[{"case_id":"a","rankings":{"dense":{"ids":[1,2]},"bm25":{"ids":[3,4]}}}]
        cases={"a":{"case_id":"a","query":"q","gold_passage_ids":[3]}}
        r=summarize(evaluate(rows,cases,2,[0.,1.],lambda q,ids:ids))
        self.assertEqual(r["0.0"]["rescued_gold_total"],1)
        self.assertEqual(r["1.0"]["recall_candidates"],0)
        self.assertEqual(r["0.0"]["rerank"]["recall_at_10"],1)

    def test_cache_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/"data.jsonl"
            data.write_text(json.dumps({"case_id":"a","query":"q","gold_passage_ids":[2]})+"\n")
            d=list(range(1,11));s=list(range(11,21));h=weighted_rrf(d,s,10,.5)
            rankings={n:{"ids":ids} for n,ids in [("dense",d),("bm25",s),("hybrid",h),
                ("dense_rerank",d),("hybrid_rerank",h)]}
            (root/"rows.jsonl").write_text(json.dumps({"case_id":"a","rankings":rankings})+"\n")
            (root/"manifest.json").write_text(json.dumps({"dataset_sha256":hashlib.sha256(data.read_bytes()).hexdigest(),
                "k":10,"case_ids":["a"]}))
            (root/"complete.json").write_text('{"cases":1}')
            self.assertEqual(len(load_cache(root,data)[1]),1)
            data.write_text(data.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"SHA256"):
                load_cache(root,data)


if __name__=="__main__":
    unittest.main()
