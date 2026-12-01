import unittest

from aether.memory.store import Kind, MemoryStore, Status, WorkingMemory


class MemoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.m = MemoryStore(":memory:")

    def test_add_and_search_ranks_by_relevance(self):
        a = self.m.add(Kind.SEMANTIC, "Foton jest kwantem promieniowania elektromagnetycznego", subject="fizyka",
                       confidence=0.9, sources=["encyclopedia:wiki/Foton"])
        self.m.add(Kind.SEMANTIC, "Kot jest ssakiem", subject="biologia")
        hits = self.m.search("czym jest foton")
        self.assertEqual(hits[0].id, a)
        self.assertEqual(hits[0].sources, ["encyclopedia:wiki/Foton"])

    def test_search_is_diacritic_insensitive_and_safe(self):
        self.m.add(Kind.SEMANTIC, "Równanie Schrödingera opisuje ewolucję funkcji falowej")
        self.assertEqual(len(self.m.search("rownanie schrodingera")), 1)
        self.assertEqual(self.m.search('"); DROP TABLE memories; --'), [])
        self.assertEqual(self.m.search("   "), [])

    def test_supersede_keeps_history_and_hides_old(self):
        old = self.m.add(Kind.SEMANTIC, "Pluton jest dziewiątą planetą", subject="astronomia")
        new = self.m.supersede(old, "Pluton jest planetą karłowatą (IAU 2006)", reason="reklasyfikacja IAU")
        hits = self.m.search("Pluton")
        self.assertEqual([h.id for h in hits], [new])
        o = self.m.get(old)
        self.assertEqual((o.status, o.superseded_by), (Status.SUPERSEDED, new))
        self.assertEqual(self.m.get(new).meta["supersedes"], old)
        self.assertEqual(len(self.m.search("Pluton", include_inactive=True)), 2)
        with self.assertRaises(ValueError):
            self.m.supersede(old, "x", reason="again")

    def test_retract_and_expire(self):
        r = self.m.add(Kind.SEMANTIC, "Błędny fakt o Marsie")
        self.m.retract(r, "sprzeczny z trzema źródłami")
        self.assertEqual(self.m.search("Marsie"), [])
        e = self.m.add(Kind.SEMANTIC, "Aktualna wersja biblioteki to 1.0", valid_until=100.0)
        self.assertEqual(self.m.search("wersja biblioteki"), [])  # already past valid_until
        self.assertEqual(self.m.expire_stale(now=200.0), 1)
        self.assertIs(self.m.get(e).status, Status.EXPIRED)

    def test_consolidate_merges_duplicates(self):
        a = self.m.add(Kind.SEMANTIC, "Woda wrze w 100 °C przy 1 atm", sources=["s1"], confidence=0.6)
        b = self.m.add(Kind.SEMANTIC, "woda wrze w 100 °C  przy 1 atm", sources=["s2"], confidence=0.8)
        self.assertEqual(self.m.consolidate(), 1)
        kept = self.m.get(a)
        self.assertEqual((kept.sources, kept.confidence), (["s1", "s2"], 0.8))
        self.assertIs(self.m.get(b).status, Status.SUPERSEDED)

    def test_procedure_track_record(self):
        p = self.m.record_procedure("Debugowanie ImportError", ["sprawdź sys.path", "sprawdź venv"])
        self.m.report_procedure_result(p, True)
        self.m.report_procedure_result(p, True)
        conf = self.m.report_procedure_result(p, False)
        self.assertAlmostEqual(conf, 3 / 5)

    def test_episode_and_forget(self):
        e = self.m.record_episode("policz całkę", "użyto sympy", "wynik poprawny", success=True)
        self.assertTrue(self.m.get(e).meta["success"])
        self.m.forget(e)
        self.assertIsNone(self.m.get(e))
        self.assertEqual(self.m.search("całkę", include_inactive=True), [])


class WorkingMemoryTest(unittest.TestCase):
    def test_bounded_with_pins(self):
        w = WorkingMemory(max_items=2)
        w.pin("cel: X")
        for i in range(5):
            w.add(f"krok {i}")
        self.assertEqual(w.render().splitlines(), ["cel: X", "krok 3", "krok 4"])


if __name__ == "__main__":
    unittest.main()
