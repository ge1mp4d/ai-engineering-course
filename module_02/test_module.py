import unittest
import json
from structured_output import parse_ticket
from prompt_lab import pick_category


class TestTickets(unittest.TestCase):
    def test_registry(self):
        for code, expected in [("KM-101", "КМ-101"), ("км 101", "КМ-101"), (None, None)]:
            data = dict(category="инцидент", priority="высокий", summary="Сбой", equipment_id=code)
            self.assertEqual(parse_ticket(json.dumps(data)).equipment_id, expected)
        data["equipment_id"] = "ЗЗ-999"
        self.assertIsNone(parse_ticket(json.dumps(data)))

    def test_invalid(self):
        for text in ("", "нет", "{oops}", '{"priority":"?"}'):
            self.assertIsNone(parse_ticket(text))

    def test_category(self):
        self.assertEqual(pick_category("Сбой доступа. Категория: ИНЦИДЕНТ."), "инцидент")
