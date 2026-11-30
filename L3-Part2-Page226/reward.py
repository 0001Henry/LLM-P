from swift.plugin import ORM, orms

from math_data import is_correct


class GSM8KExact(ORM):
    def __call__(self, completions, solution, **kwargs):
        return [float(is_correct(text, answer)) for text, answer in zip(completions, solution)]


orms['hw_gsm8k_exact'] = GSM8KExact
