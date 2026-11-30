import unittest

from math_data import is_correct


class MathScoringTest(unittest.TestCase):
    def test_number_equivalence(self):
        self.assertTrue(is_correct('Reasoning.\n#### +1,000.00\n', '1000'))
        self.assertTrue(is_correct('#### -3.5', '-3.50'))

    def test_not_rewarded(self):
        for text in ('The answer is 2', '#### 2\n#### 2', '#### 2\nNo, sorry',
                     '#### 22', '#### 2,0', '#### 2 apples', 'x #### 2'):
            self.assertFalse(is_correct(text, '2'), text)


if __name__ == '__main__':
    unittest.main()
