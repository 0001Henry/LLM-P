import copy
import json
from pathlib import Path
import unittest
from assistant import obligations, parse, verify

ROWS=json.loads((Path(__file__).parent/'data.json').read_text())


class AssistantTests(unittest.TestCase):
    def test_oracle_against_frozen_labels(self):
        for row in ROWS:
            self.assertEqual(obligations(row['request'])[0],row['gold'],row['id'])

    def test_invalid_output(self):
        for text in ['不是JSON','[]','{"decision":"允许"}']:
            self.assertIsNone(parse(text))
            self.assertEqual(verify(ROWS[0]['request'],text)['validation'],'corrected')
            self.assertEqual(verify(ROWS[0]['request'],text)['decision'],'允许')

    def test_good_answer(self):
        answer=json.dumps(dict(decision='允许',evidence=['R1','F1','F2'],message='材料条件满足。'))
        self.assertEqual(verify(ROWS[0]['request'],answer)['validation'],'accepted')

    def test_wrong_person_cannot_approve(self):
        answer=json.dumps(dict(decision='允许',evidence=['R1','F1','F2'],message='可以。'))
        self.assertEqual(verify(ROWS[4]['request'],answer)['decision'],'信息不足')

    def test_missing_and_fake_citation(self):
        for ids in [['R1'],['R1','F1','F2','FAKE']]:
            answer=json.dumps(dict(decision='允许',evidence=ids,message='可以。'))
            self.assertEqual(verify(ROWS[0]['request'],answer)['validation'],'corrected')

    def test_other_task_fact(self):
        request=copy.deepcopy(ROWS[0]['request'])
        request['facts'][0]['task']='另一业务'
        self.assertEqual(obligations(request)[0],'信息不足')

    def test_missing_input_rejected(self):
        with self.assertRaises(ValueError):
            obligations({})

    def test_holdout_tasks_disjoint(self):
        dev={r['request']['task'] for r in ROWS if r['split']=='dev'}
        test={r['request']['task'] for r in ROWS if r['split']=='test'}
        self.assertFalse(dev & test)


if __name__=='__main__':
    unittest.main()
