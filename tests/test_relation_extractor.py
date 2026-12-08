import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from relation_extractor import shortest_path, path_signature, relation_class, extract
class Starter(unittest.TestCase):
    def test_direct_path(self):
        self.assertEqual(shortest_path({1:{2},2:{1}},1,2),[1,2])
    def test_out_of_scope(self):
        g={1:{2},2:{1,3},3:{2,4},4:{3}}
        self.assertIsNone(shortest_path(g,1,4,max_edges=2))
    def test_direct_class(self):
        self.assertEqual(relation_class({1:{"deprel":"root"},2:{"deprel":"obj"}},[1,2],{"effective_via":["conj"],"max_edges":3}),"DIRECT")
    def test_effective(self):
        info={1:{"head":0,"deprel":"root"},
              2:{"head":1,"deprel":"obj"},
              3:{"head":2,"deprel":"conj"}}
        self.assertEqual(relation_class(info,[1,2,3],{"effective_via":["conj"],"max_edges":3}),"EFFECTIVE_DIRECT")
    def test_mediated(self):
        info={1:{"head":0,"deprel":"root"},
              2:{"head":1,"deprel":"obl"},
              3:{"head":2,"deprel":"nmod"}}
        self.assertEqual(relation_class(info,[1,2,3],{"effective_via":["conj"],"max_edges":3}),"MEDIATED")
    def test_path_signature(self):
        info={1:{"head":0,"deprel":"root"},2:{"head":1,"deprel":"obj"},3:{"head":2,"deprel":"conj"}}
        self.assertEqual(path_signature(info,[1,2,3]),"1 -obj-> 2 | 2 -conj-> 3")
    def test_reverse_direct_rejected(self):
        tokens = [["1","V","V","VERB","_","_","0","root","_","_"],
                  ["2","N","N","NOUN","_","_","1","obj","_","_"],
                  ["3","W","W","VERB","_","_","2","acl","_","_"]]
        cfg = {"predicate_upos":["VERB"],"filler_upos":["NOUN"],
               "direct_deprels":["obj"],"effective_via":["conj"],
               "max_edges":3}
        rows = extract([{"sent_id":"r","tokens":tokens}],cfg)
        self.assertFalse(any(r["predicate_id"]==3 for r in rows))
    def test_effective_uses_actual_edges(self):
        info = {1:{"head":2,"deprel":"acl"},
                2:{"head":4,"deprel":"conj"},
                3:{"head":2,"deprel":"obj"}}
        self.assertEqual(relation_class(info,[1,2,3],
                         {"effective_via":["conj"],"max_edges":3}),
                         "MEDIATED")
if __name__=="__main__": unittest.main()
