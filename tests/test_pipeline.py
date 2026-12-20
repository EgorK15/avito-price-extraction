import unittest

from price.data import Chat, NONE
from price.metrics import Candidate
from pipeline.postprocess import apply
from pipeline.roles import stored_labels
from pipeline.bargain import active, sources


def decide(buyer, old, price, *, vertical="Realty", seller=""):
    rows = [Chat("sample", vertical, ((True, seller), (False, buyer)))]
    start = buyer.index(price)
    pool = [Candidate(price, 0., 1, start, start + len(price))]
    return apply(rows, {"sample":old}, {"sample":pool})["sample"]


class PriceContextTests(unittest.TestCase):
    def test_rent_with_duration(self):
        for value in ("31", "39 500", "42к"):
            text = f"Хочу снять на 8 месяцев по {value}"
            self.assertEqual(decide(text, NONE, value), value)
            self.assertEqual(decide(text + " в залог", NONE, value), NONE)
            self.assertEqual(decide("Ищу на 8 месяцев", NONE, "8"), NONE)

    def test_trade_and_repeated_amounts(self):
        self.assertEqual(decide("Хочу обмен, 900", "900", "900",
                                seller="Во сколько оцениваете машину?"), NONE)
        self.assertEqual(decide("Обмен, 900. Готов купить за 900", "900", "900",
                                seller="Во сколько оцениваете машину?"), "900")
        span = "850 с собой, отдадите за 850"
        self.assertEqual(decide("У меня " + span, span, "850"), "850")

    def test_services(self):
        self.assertEqual(decide("Форма 42", "42", "42", vertical="Services"), NONE)
        self.assertEqual(decide("Форма 42. Заплачу 42", "42", "42", vertical="Services"), "42")
        self.assertEqual(decide("Думаю, за 6200 нормально.", NONE, "6200", vertical="Services"), "6200")
        self.assertEqual(decide("У меня 6200", NONE, "6200", vertical="Services"), NONE)

    def test_training_role_alignment_and_synthetic_batch(self):
        self.assertEqual(stored_labels([]), (None, {}))
        self.assertEqual({len(values) for values in sources().values()}, {192})
        self.assertEqual(sum(active("bargain")), 14)
