import unittest

from aether.reasoning.claims import Evidence, SourceReliability, Stance, Verdict, assess, assess_compound

S, R = Stance.SUPPORTS, Stance.REFUTES


class ClaimTest(unittest.TestCase):
    def test_user_assertion_alone_is_not_enough(self):
        a = assess("X", [Evidence("Użytkownik twierdzi, że X", "user_assertion", S)])
        self.assertIs(a.verdict, Verdict.INSUFFICIENT)

    def test_teacher_alone_is_not_authority(self):
        a = assess("X", [Evidence("Nauczyciel: X", "teacher", S)])
        self.assertIsNot(a.verdict, Verdict.AGREE)

    def test_independent_sources_agree(self):
        a = assess("X", [Evidence("e1", "encyclopedia:wiki", S), Evidence("e2", "peer_reviewed:doi1", S)])
        self.assertIs(a.verdict, Verdict.AGREE)

    def test_disagrees_with_user_on_evidence(self):
        a = assess("X", [Evidence("u", "user_assertion", S),
                         Evidence("test nie przechodzi", "verified_computation", R)])
        self.assertIs(a.verdict, Verdict.DISAGREE)

    def test_repetition_from_one_source_does_not_add_up(self):
        one = assess("X", [Evidence("a", "web:blog", S)])
        many = assess("X", [Evidence(f"a{i}", "web:blog", S) for i in range(20)])
        self.assertAlmostEqual(one.confidence, many.confidence)

    def test_conflicting(self):
        a = assess("X", [Evidence("a", "peer_reviewed:p1", S), Evidence("b", "peer_reviewed:p2", R)])
        self.assertIs(a.verdict, Verdict.CONFLICTING)

    def test_changes_mind_with_better_evidence(self):
        ev = [Evidence("a", "encyclopedia:wiki", S), Evidence("b", "official_docs:x", S)]
        self.assertIs(assess("X", ev).verdict, Verdict.AGREE)
        ev.append(Evidence("obliczenie pokazuje ¬X", "verified_computation", R))
        self.assertIsNot(assess("X", ev).verdict, Verdict.AGREE)

    def test_teacher_reliability_drops_with_errors(self):
        rel = SourceReliability()
        before = rel.reliability("teacher")
        for _ in range(10):
            rel.record("teacher", was_correct=False)
        self.assertLess(rel.reliability("teacher"), before)
        self.assertLess(rel.reliability("teacher"), 0.5)
        # a source with a bad record now carries no weight in favour of its claims
        a = assess("X", [Evidence("t", "teacher", S)], rel)
        self.assertEqual(a.support_weight, 0.0)

    def test_per_identifier_track_record(self):
        rel = SourceReliability()
        rel.record("web:bad.example", False)
        self.assertLess(rel.reliability("web:bad.example"), rel.reliability("web:other.example"))

    def test_compound_partial(self):
        yes = assess("A", [Evidence("a", "encyclopedia:w", S), Evidence("b", "peer_reviewed:p", S)])
        no = assess("B", [Evidence("c", "verified_computation", R)])
        self.assertIs(assess_compound("A i B", [yes, no]).verdict, Verdict.PARTIAL)


if __name__ == "__main__":
    unittest.main()
