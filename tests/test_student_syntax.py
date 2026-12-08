import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relation_extractor import extract


CONFIG = json.loads(
    (ROOT / "config/pattern.json").read_text(
        encoding="utf-8"
    )
)


def token(i, form, lemma, upos, head, rel):
    return [
        str(i), form, lemma, upos,
        "_", "_", str(head), rel, "_", "_"
    ]


def sentence(*tokens):
    return [{
        "sent_id": "student_test",
        "tokens": list(tokens)
    }]


class StudentSyntaxTests(unittest.TestCase):

    def test_multiple_fillers(self):
        data = sentence(
            token(1, "Передал", "передать", "VERB", 0, "root"),
            token(2, "книгу", "книга", "NOUN", 1, "obj"),
            token(3, "студенту", "студент", "NOUN", 1, "iobj")
        )

        rows = extract(data, CONFIG)

        self.assertEqual(len(rows), 2)
        self.assertEqual(
            {r["filler_id"] for r in rows}, {2, 3}
        )

    def test_subject_excluded(self):
        data = sentence(
            token(1, "Студент", "студент", "NOUN", 2, "nsubj"),
            token(2, "работает", "работать", "VERB", 0, "root")
        )

        self.assertEqual(extract(data, CONFIG), [])

    def test_filler_upos_filter(self):
        data = sentence(
            token(1, "Работал", "работать", "VERB", 0, "root"),
            token(2, "долго", "долго", "ADV", 1, "advmod")
        )

        self.assertEqual(extract(data, CONFIG), [])

    def test_pronoun_iobj(self):
        data = sentence(
            token(1, "Помог", "помочь", "VERB", 0, "root"),
            token(2, "ему", "он", "PRON", 1, "iobj")
        )

        rows = extract(data, CONFIG)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["role"], "iobj")
        self.assertEqual(rows[0]["relation_class"], "DIRECT")

    def test_three_edge_boundary(self):
        data = sentence(
            token(1, "Изучил", "изучить", "VERB", 0, "root"),
            token(2, "структуру", "структура", "NOUN", 1, "obj"),
            token(3, "системы", "система", "NOUN", 2, "nmod"),
            token(4, "управления", "управление", "NOUN", 3, "nmod")
        )

        rows = extract(data, CONFIG)

        row = next(r for r in rows if r["filler_id"] == 4)

        self.assertEqual(row["path_edges"], 3)
        self.assertEqual(row["relation_class"], "MEDIATED")
        self.assertEqual(row["role"], "nmod")

    def test_four_edges_excluded(self):
        data = sentence(
            token(1, "Изучил", "изучить", "VERB", 0, "root"),
            token(2, "структуру", "структура", "NOUN", 1, "obj"),
            token(3, "системы", "система", "NOUN", 2, "nmod"),
            token(4, "управления", "управление", "NOUN", 3, "nmod"),
            token(5, "данными", "данные", "NOUN", 4, "nmod")
        )

        rows = extract(data, CONFIG)

        self.assertNotIn(
            5, {r["filler_id"] for r in rows}
        )

    def test_path_without_allowed_labels(self):
        data = sentence(
            token(1, "Работает", "работать", "VERB", 0, "root"),
            token(2, "сотрудник", "сотрудник", "NOUN", 1, "nsubj"),
            token(3, "отдела", "отдел", "NOUN", 2, "nmod")
        )

        self.assertEqual(extract(data, CONFIG), [])

    def test_regression_obj_to_nmod(self):
        original = sentence(
            token(1, "Сравнил", "сравнить", "VERB", 0, "root"),
            token(2, "методы", "метод", "NOUN", 1, "obj")
        )

        modified = sentence(
            token(1, "Сравнил", "сравнить", "VERB", 0, "root"),
            token(2, "методы", "метод", "NOUN", 1, "nmod")
        )

        self.assertEqual(len(extract(original, CONFIG)), 1)
        self.assertEqual(len(extract(modified, CONFIG)), 0)


if __name__ == "__main__":
    unittest.main()
