import unittest
from langchain_core.runnables import RunnableLambda
import multi_chain as m
import rag_lcel as r
import simple_chain as s


class TestChains(unittest.TestCase):
    def test_categories(self):
        model = RunnableLambda(lambda _: "Доступ? Категория: Инцидент.")
        chain = s.build_classify_chain(model)
        self.assertEqual(chain.invoke({"question": "?"}), "инцидент")
        self.assertEqual(s.route_answer(dict(category="?"), model)["action"], "специалисту")

    def test_window(self):
        h = [r.HumanMessage(content="A"), r.AIMessage(content="B")]
        self.assertEqual(r.trim_history(h, 1), [])
        self.assertEqual(len(h), 2)
        self.assertEqual(r.dialog_step("Отпуск?", [], None)["standalone"], "Отпуск?")

    def test_routes(self):
        def forbidden(_):
            self.fail("Model called")
        router = m.build_router_chain(RunnableLambda(forbidden))
        self.assertEqual(router.invoke({"question": "искрит датчик"})["route"], "safety -> человеку")
        self.assertEqual(router.invoke({"question": "?"})["route"], "уточнить")
        self.assertTrue(m.mentions_equipment("KM-101 шумит"))
