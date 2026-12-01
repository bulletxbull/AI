import json
import tempfile
import unittest
from pathlib import Path

from aether.memory.knowledge import KnowledgeIndex
from aether.memory.store import MemoryStore
from aether.reasoning.calc import evaluate, find_calculations, is_pure_calculation
from aether.reasoning.engine import Reasoner


class CharTokenizer:
    eos_id = 0
    special = {t: 0x110000 + i for i, t in enumerate(("<|system|>", "<|user|>", "<|assistant|>", "<|end|>"))}

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        names = {v: k for k, v in self.special.items()}
        return "".join(names.get(i, chr(i) if i < 0x110000 else "") for i in ids)


class ScriptedLM:
    """Stands in for FastLM: returns scripted continuations with given mean log-probabilities."""

    def __init__(self, replies):
        self.tokenizer = CharTokenizer()
        self.max_seq_len = 4000
        self.replies = list(replies)   # [(text, logprob per token)]
        self.contexts = []
        self.i = 0

    def prime(self, ids):
        self.contexts.append(self.tokenizer.decode(ids))
        return ids

    def continue_from_prime(self, ctx, max_new_tokens, temperature, top_k, top_p, stop_ids, repeat_penalty=1.0):
        text, lp = self.replies[self.i % len(self.replies)]
        self.i += 1
        for c in text[:max_new_tokens]:
            yield ord(c), lp

    def text_stream(self, ids):
        for i in ids:
            yield chr(i)


def make_index(d: Path) -> KnowledgeIndex:
    src = d / "wiki.jsonl"
    docs = [("Kraków", "Kraków – miasto na prawach powiatu w południowej Polsce, położone nad Wisłą. "
                       "Stolica województwa małopolskiego."),
            ("Wisła", "Wisła – najdłuższa rzeka Polski, długość 1047 km, uchodzi do Morza Bałtyckiego."),
            ("Foton", "Foton – cząstka elementarna, kwant promieniowania elektromagnetycznego.")]
    with src.open("w", encoding="utf-8") as f:
        for title, text in docs:
            f.write(json.dumps({"title": title, "text": f"{title}\n\n{text}", "url": f"https://pl.wikipedia.org/wiki/{title}",
                                "source": "wikipedia-pl", "license": "CC BY-SA 4.0"}, ensure_ascii=False) + "\n")
    idx = KnowledgeIndex(d / "k.sqlite3")
    idx.build([src], log=lambda *_: None)
    return idx


class KnowledgeTest(unittest.TestCase):
    def test_inflected_query_finds_article(self):
        with tempfile.TemporaryDirectory() as d:
            idx = make_index(Path(d))
            self.assertEqual(idx.search("Co wiesz o Krakowie?")[0].title, "Kraków")
            self.assertEqual(idx.search("jak długa jest rzeka Wisła")[0].title, "Wisła")
            self.assertEqual(idx.search("i to jest")[:1], [])        # only stopwords → nothing
            self.assertEqual(idx.search('"; DROP TABLE chunks; --'), [])  # injection-safe


class CalcTest(unittest.TestCase):
    def test_exact_and_safe(self):
        self.assertEqual(find_calculations("Ile to 17*23?"), [("17*23", "391")])
        self.assertEqual(find_calculations("ile to 12 razy 13")[0][1], "156")
        self.assertTrue(is_pure_calculation("policz 2^10 + 5"))
        self.assertFalse(is_pure_calculation("Kiedy była bitwa pod Grunwaldem?"))
        self.assertEqual(find_calculations("Wojna trwała 1939-1945"), [])
        self.assertEqual(find_calculations("1000 - 357 ="), [("1000 - 357", "643")])
        for bad in ("__import__('os')", "9**9**9", "1/0", "a+1"):
            with self.assertRaises(ValueError):
                evaluate(bad)


class ReasonerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.idx = make_index(Path(self.dir.name))
        self.memory = MemoryStore(":memory:")

    def tearDown(self):
        self.dir.cleanup()

    def test_level0_streams_without_reasoning(self):
        lm = ScriptedLM([(" ok", -1.0)])
        tokens = []
        res = Reasoner(lm, self.idx, self.memory).answer("Kraków", 0, on_token=tokens.append)
        self.assertEqual((res.text, res.steps, res.streamed), (" ok", [], True))
        self.assertEqual("".join(tokens), " ok")

    def test_level1_puts_facts_in_context(self):
        lm = ScriptedLM([(" leży nad Wisłą.", -1.0)])
        res = Reasoner(lm, self.idx, self.memory).answer("Kraków leży", 1)
        self.assertIn("Stolica województwa małopolskiego", lm.contexts[-1])
        self.assertTrue(lm.contexts[-1].endswith("Kraków leży"))
        self.assertTrue(any(s.kind == "fakt" and "Kraków" in s.text for s in res.steps))

    def test_level2_prefers_grounded_candidate(self):
        lm = ScriptedLM([(" jest stolicą Francji i leży nad Sekwaną.", -0.5),            # confident but unsupported
                         (" leży nad Wisłą, stolica województwa małopolskiego.", -1.0)])  # supported by sources
        res = Reasoner(lm, self.idx, self.memory, n_candidates=2).answer("Kraków", 2)
        self.assertIn("Wisłą", res.text)
        self.assertEqual(len(res.candidates), 2)
        self.assertTrue(any(s.kind == "wybór" for s in res.steps))

    def test_level3_calculation_and_verification(self):
        lm = ScriptedLM([("never used", -1.0)])
        for level in (1, 2, 3):
            res = Reasoner(lm, self.idx, self.memory).answer("Ile to 17*23?", level)
            self.assertEqual((res.text, res.computed), ("17*23 = 391", True))
        self.assertEqual(lm.contexts, [])  # the model was never asked to guess arithmetic
        res = Reasoner(lm, self.idx, self.memory).answer("ile to 2+2?", 2)
        self.assertEqual(res.text, "2+2 = 4")
        self.assertFalse(any(s.kind == "luka" for s in res.steps))  # arithmetic is not a knowledge gap

        lm = ScriptedLM([(" Wisła ma długość 1047 km. Księżyc jest zrobiony z sera.", -1.0)])
        res = Reasoner(lm, self.idx, self.memory, n_candidates=1).answer("Wisła", 3)
        checks = [(s.text, s.data["ok"]) for s in res.steps if s.kind == "sprawdzenie"]
        self.assertEqual([ok for _, ok in checks], [True, False], checks)
        self.assertEqual(res.support, 0.5)

    def test_memory_used_and_gaps_recorded(self):
        self.memory.add("semantic", "Ola buduje AETHER na laptopie z kartą Quadro", confidence=0.9)
        lm = ScriptedLM([(" tak.", -1.0)])
        res = Reasoner(lm, None, self.memory).answer("Na czym AETHER jest budowany? Quadro", 1)
        self.assertTrue(any(s.data.get("url", "").startswith("pamięć") for s in res.steps if s.kind == "fakt"))
        Reasoner(lm, self.idx, self.memory).answer("teleportacja kwarków zielonych", 1)
        gaps = [m for m in self.memory.search("teleportacja", kinds=["episodic"]) if m.meta.get("gap")]
        self.assertEqual(len(gaps), 1)


class ConversationTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.idx = make_index(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_small_talk_skips_knowledge_and_uses_dialogue_line(self):
        lm = ScriptedLM([("Cześć, co słychać?\nI dalej", -1.0)])
        res = Reasoner(lm, self.idx, MemoryStore(":memory:"), n_candidates=1).answer("hej", 2)
        self.assertFalse(any(s.kind in ("fakt", "luka") for s in res.steps))
        self.assertEqual(lm.contexts[-1], "— hej\n—")
        self.assertTrue(any(s.kind == "rozmowa" for s in res.steps))
        self.assertEqual(res.text, "Cześć, co słychać?")  # one dialogue line
        self.assertFalse(res.echo_prompt)

    def test_empty_candidate_never_wins(self):
        lm = ScriptedLM([("", -0.01), ("Dzień dobry!", -0.9)])
        res = Reasoner(lm, None, None, n_candidates=2).answer("?", 2)
        self.assertEqual(res.text, "Dzień dobry!")

    def test_low_confidence_keeps_model_words_and_warns(self):
        lm = ScriptedLM([("Węty.", -3.0), ("W. Morawski – wieś w Polsce położona w województwie.", -1.4)])
        res = Reasoner(lm, None, None, n_candidates=2).answer("wow umiesz matme", 2)
        self.assertTrue(res.low_confidence)
        self.assertIn(res.text, [c.text for c in res.candidates])  # always generated text, never a canned reply
        self.assertTrue(any(s.kind == "niepewność" for s in res.steps))

    def test_interjections_are_small_talk(self):
        from aether.reasoning.engine import is_smalltalk
        for t in ("huh?", "wow", "xd", "haha", "hę?"):
            self.assertTrue(is_smalltalk(t), t)
        self.assertFalse(is_smalltalk("Huh – egipskie bóstwo"))

    def test_chat_mode_puts_facts_in_system_message(self):
        lm = ScriptedLM([("Kraków leży nad Wisłą.", -1.0)])
        hist = [{"role": "user", "content": "hej"}, {"role": "assistant", "content": "Cześć!"}]
        res = Reasoner(lm, self.idx, None, n_candidates=1).answer("Gdzie leży Kraków?", 2, history=hist)
        ctx = lm.contexts[-1]
        self.assertTrue(ctx.startswith("<|system|>Fakty:\n[1] Kraków:"), ctx[:80])
        self.assertIn("<|user|>hej<|end|><|assistant|>Cześć!<|end|>", ctx)
        self.assertTrue(ctx.endswith("<|user|>Gdzie leży Kraków?<|end|><|assistant|>"))
        self.assertEqual(res.text, "Kraków leży nad Wisłą.")


class MemoryAndGenerationTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.idx = make_index(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_followup_searches_with_previous_topic_and_model_sees_history(self):
        from aether.memory.conversation import Conversation
        mem = MemoryStore(":memory:")
        conv = Conversation(mem)
        lm = ScriptedLM([("Kraków leży nad Wisłą.", -0.5)])
        lm.is_chat_model = True
        r = Reasoner(lm, self.idx, None, n_candidates=1)
        first = r.answer("Gdzie leży Kraków?", effort="high", conversation=conv)
        conv.add("Gdzie leży Kraków?", first.text, topic=first.topic, source_title="Kraków")
        second = r.answer("a jaka rzeka?", effort="high", conversation=conv)
        self.assertEqual(second.followup_of, "Gdzie leży Kraków?")
        self.assertTrue(any(s.kind == "pamięć" for s in second.steps))
        self.assertTrue(any(s.kind == "fakt" and "Kraków" in s.text for s in second.steps))
        self.assertIn("<|user|>Gdzie leży Kraków?<|end|><|assistant|>Kraków leży nad Wisłą.<|end|>", lm.contexts[-1])
        # survives a restart: the exchange is in long-term memory and is restored
        restored = Conversation(mem)
        self.assertEqual(restored.restored, 1)
        self.assertEqual(restored.turns[0].user, "Gdzie leży Kraków?")

    def test_new_subject_is_not_a_followup(self):
        from aether.memory.conversation import Conversation
        conv = Conversation()
        conv.add("Gdzie leży Kraków?", "…", topic=["kraków"], source_title="Kraków")
        for t, expected in [("a kiedy powstał?", True), ("Kim był Kopernik?", False), ("hej", False),
                            ("ile trwała?", True)]:
            self.assertEqual(conv.is_followup(t), expected, t)

    def test_questions_addressed_to_aether_skip_the_encyclopedia(self):
        from aether.reasoning.engine import addressed_to_me, is_smalltalk
        self.assertTrue(is_smalltalk("Jeśli użytkownik mówi coś, z czym się nie zgadzasz, jak podejmiesz decyzję?"))
        self.assertTrue(is_smalltalk("Masz 3 pudełka. Jak ustalisz zawartość pudełek, otwierając tylko jedno?"))
        self.assertFalse(addressed_to_me("Czy wiesz, kim był Mikołaj Kopernik?"))
        self.assertFalse(is_smalltalk("Kim był Mikołaj Kopernik?"))

    def test_dont_know_loses_when_the_exact_article_was_found(self):
        lm = ScriptedLM([("Nie wiem tego na pewno.", -0.1), ("Kraków leży nad Wisłą.", -0.9)])
        lm.is_chat_model = True
        res = Reasoner(lm, self.idx, None, n_candidates=2).answer("Gdzie leży Kraków?", effort="high", history=[])
        self.assertEqual(res.text, "Kraków leży nad Wisłą.")

    def test_variants_are_generated_live_and_answer_has_token_pieces(self):
        events = []
        lm = ScriptedLM([(" Cześć! W czym mogę pomóc?", -0.3)])
        res = Reasoner(lm, None, None, n_candidates=2).answer(
            "hej", 2, on_candidate=lambda e, n, p: events.append((e, n, p)))
        self.assertEqual([e for e in events if e[0] == "start"], [("start", 1, ""), ("start", 2, "")])
        self.assertEqual("".join(p for e, n, p in events if e == "token" and n == 1), " Cześć! W czym mogę pomóc?")
        self.assertEqual("".join(res.pieces).strip(), res.text)
        self.assertGreater(len(res.pieces), 5)


class EffortTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.idx = make_index(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_aliases(self):
        from aether.reasoning.engine import effort_from
        self.assertEqual(effort_from("very high").name, "very-high")
        self.assertIsNone(effort_from("maximum"))  # only LOW, MEDIUM, HIGH, VERY HIGH, MAX, ULTRA exist
        self.assertEqual(effort_from("ULTRA").name, "ultra")
        self.assertIsNone(effort_from("turbo"))

    def test_more_effort_means_more_work(self):
        from aether.reasoning.engine import EFFORTS
        work = []
        for name in EFFORTS:
            lm = ScriptedLM([(" leży nad Wisłą, stolica województwa małopolskiego.", -1.0), (" coś innego.", -0.8)])
            res = Reasoner(lm, self.idx, None).answer("Kraków leży", effort=name)
            self.assertEqual(res.effort, name)
            work.append((name, len(res.candidates), sum(s.kind == "fakt" for s in res.steps)))
        n_cands = [c for _, c, _ in work]
        self.assertEqual(n_cands, [0, 0, 4, 8, 12, 16])
        self.assertEqual([f for _, _, f in work][0], 0)  # low: no retrieval

    def test_ultra_expands_search_and_verification_affects_choice(self):
        lm = ScriptedLM([(" ma 7 milionów mieszkańców i metro.", -0.4),                       # unsupported
                         (" leży nad Wisłą. Jest stolicą województwa małopolskiego.", -1.2)])  # supported
        res = Reasoner(lm, self.idx, None).answer("Kraków", effort="ultra")
        self.assertFalse(any(s.kind == "rozszerzenie" for s in res.steps))  # exact article found: no expansion
        self.assertIn("Wisłą", res.text)
        self.assertEqual(res.support, 1.0)
        temps = {s.data["temperature"] for s in res.steps if s.kind == "kandydat"}
        self.assertEqual(len(temps), 2)  # two temperatures
        res = Reasoner(ScriptedLM([(" rzeka.", -1.0)]), self.idx, None).answer("najdłuższa rzeka Polski", effort="ultra")
        self.assertTrue(any(s.kind == "rozszerzenie" for s in res.steps))  # no exact article: search again


class VerificationTest(unittest.TestCase):
    def test_names_must_match_one_fact(self):
        from aether.reasoning.engine import confirmed_by, content_stems
        krakow = content_stems("Kraków – miasto w południowej Polsce nad Wisłą. Polski klub piłkarski Cracovia "
                               "z siedzibą w Krakowie.")
        warsaw = content_stems("Warszawa – stolica Polski nad Wisłą.")
        self.assertTrue(confirmed_by("Kraków leży nad Wisłą w Polsce.", [krakow]))
        # the case that used to be marked "100% confirmed": words appear in the facts, but the city does not
        self.assertFalse(confirmed_by("To polski klub piłkarski z siedzibą w Warszawie.", [krakow]))
        # names spread over two different facts do not support a sentence either
        self.assertFalse(confirmed_by("Cracovia gra nad Wisłą w Warszawie.", [krakow, warsaw]))
        # Known limit, stated in the UI: the check is lexical. A sentence built only from one fact's words and
        # names but with a wrong relation ("Cracovia jest stolicą Polski") is still reported as source-based.
        self.assertTrue(confirmed_by("Klub piłkarski Cracovia jest stolicą Polski.", [krakow]))


class QualityTest(unittest.TestCase):
    def test_loops_and_language_switch_penalized(self):
        from aether.reasoning.engine import quality
        prose = "Kraków leży nad Wisłą i jest jednym z najstarszych miast w Polsce."
        good = quality(prose, list(range(20)), "Kraków leży nad")
        loop = quality("TYYYYYYYYYYYYYYYYY", [5, 6, 7] * 7, "Kraków leży nad")
        code = quality("_check_exit(self._get_exit(self._get_exit))", list(range(20)), "Kraków leży nad")
        self.assertEqual(good, 0.0)
        self.assertLess(loop, -2.0)
        self.assertLess(code, -1.0)
        self.assertEqual(quality("x = f(y)", list(range(10)), "def f(y):"), 0.0)  # code is fine when asked for code
        self.assertLess(quality("родесящо.", list(range(10)), "?"), -2.0)        # switched alphabet

    def test_level2_rejects_degenerate_candidate(self):
        lm = ScriptedLM([("TYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYY", -0.3),       # very "confident" loop
                         (" jest miastem w Polsce, ważnym ośrodkiem kultury.", -1.5)])
        res = Reasoner(lm, None, None, n_candidates=2).answer("Kraków", 2)
        self.assertIn("miastem", res.text)

    def test_stops_at_paragraph(self):
        lm = ScriptedLM([(" leży nad Wisłą i jest stolicą województwa.\n\nHistoria\nZałożony w X wieku.", -1.0)])
        res = Reasoner(lm, None, None).answer("Kraków", 1)
        self.assertEqual(res.text, " leży nad Wisłą i jest stolicą województwa.")


if __name__ == "__main__":
    unittest.main()
