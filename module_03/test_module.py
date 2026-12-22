import unittest
from parse_documents import clean_text, has_text_layer, unfilled_sources
from generate_corpus import validate_equipment_id, extract_json_array
from ingestion import chunk_text


class TestCorpus(unittest.TestCase):
    def test_chunks(self):
        self.assertEqual(chunk_text("abcdef", 4, 1), ["abcd", "def"])
        self.assertEqual(chunk_text("  ", 2, 0), [])
        with self.assertRaises(ValueError):
            chunk_text("abcd", 2, 2)

    def test_pdf(self):
        self.assertFalse(unfilled_sources())
        self.assertEqual(clean_text("  a  b\n\n\n c "), "a b\n\nc")
        self.assertTrue(has_text_layer("x"*400, 2))
        self.assertFalse(has_text_layer("", 0))

    def test_generation(self):
        self.assertEqual(validate_equipment_id("KM-101"), "КМ-101")
        self.assertIsNone(validate_equipment_id("XXX"))
        self.assertEqual(extract_json_array("Ответ: ```json\n[[1]]\n```"), [[1]])
        self.assertIsNone(extract_json_array("[invalid]"))
