import json
from pathlib import Path
import unittest
from experiment import extract, markers, violations, evaluate, similarity


class TranslationTests(unittest.TestCase):
    def test_final_translation_only(self):
        self.assertEqual(extract('核对：数字3\n译文：版本3'), '版本3')

    def test_marker_preservation(self):
        self.assertEqual(markers('<DefRep> @xml:lang 3.2.7'), {'<DefRep>', '@xml:lang', '3.2.7'})
        self.assertEqual(markers('@lemmaRef属性'),{'@lemmaRef'})

    def test_verifier_cannot_see_gold(self):
        row=dict(source='A word-form without annotation 3.2',reference='秘密答案')
        self.assertEqual(violations(row,'无标注的词形3.2'),[])

    def test_notation_does_not_match_annotation(self):
        from experiment import glossary
        self.assertNotIn('notation',glossary(dict(source='annotation')))
        self.assertIn('notation',glossary(dict(source='notations')))

    def test_gold_scope_separate(self):
        row=dict(source='25',checklist=['词形.*没有.*表示'],forbidden=[])
        self.assertTrue(evaluate(row,'25 词元序列没有表示'))
        self.assertFalse(evaluate(row,'25 词形没有对应表示'))

    def test_medoid(self):
        self.assertEqual(similarity('词形标注','词形标注'),1)
        self.assertEqual(similarity('词形','数字'),0)

    def test_frozen_split(self):
        rows=json.loads((Path(__file__).parent/'data.json').read_text())
        self.assertEqual(len({r['source'] for r in rows}),16)
        self.assertEqual(sum(r['split']=='test' for r in rows),12)


if __name__=='__main__':
    unittest.main()
