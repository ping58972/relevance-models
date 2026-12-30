import unittest

from feedback import LanguageModels


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.model = LanguageModels({"a": "bike loop lock", "b": "rail loop", "c": "glass"})

    def test_distributions_are_normalized(self):
        original, rm1, rm3, feedback = self.model.expand("bike")
        self.assertEqual(feedback[0], "a")
        for model in (original, rm1, rm3):
            self.assertAlmostEqual(sum(model.values()), 1)
        self.assertGreater(rm3["bike"], rm1["bike"])

    def test_background_supports_absent_term(self):
        self.assertGreater(self.model.probability("c", "bike"), 0)
        self.assertEqual(self.model.expand("unseen"), ({}, {}, {}, []))
