import unittest

from searchbrain.official_release import lookup_official_release, node_fact, python_fact

PYTHON_HTML = """
<p>3.16 pre-release</p>
<li>Python 3.16.0rc1</li>
<li>Python 3.15.2 Oct. 25, 2026</li>
<li>Python 3.15.1</li>
<li>Python 3.14.10 Oct. 25, 2026</li>
<p>Starting with the Python 3.11.0</p>
"""

NODE_INDEX = [
    {"version": "v27.0.0-alpha.1", "lts": False, "date": "2026-11-20"},
    {"version": "v27.1.0", "lts": False, "date": "2026-11-22"},
    {"version": "v26.13.1", "lts": "Lithium", "date": "2026-11-10"},
    {"version": "v26.13.0", "lts": "Lithium", "date": "2026-10-28"},
    {"version": "v24.22.3", "lts": "Krypton", "date": "2026-11-01"},
]


class OfficialReleaseTests(unittest.TestCase):
    def test_python_page_picks_the_first_stable_release(self):
        answer, evidence = python_fact("Python 最新稳定版本号", PYTHON_HTML)
        self.assertIn("3.15.2", answer)
        self.assertIn("3.14.10", answer)
        self.assertIn("3.16", answer)
        self.assertNotIn("无法确定", answer)
        self.assertEqual(evidence.url, "https://www.python.org/downloads/")
        tagged = (
            '<span class="release-version">3.16</span>'
            '<span class="release-status">pre-release</span>'
            "<li>Python 3.15.2</li><li>Python 3.14.10</li>"
        )
        tagged_answer, _ = python_fact("Python 最新稳定版", tagged)
        self.assertIn("3.15.2", tagged_answer)
        self.assertIn("3.16 仍是预发布版", tagged_answer)

    def test_node_lts_skips_prerelease_and_older_codenames(self):
        answer, evidence = node_fact("Node.js 当前 LTS 版本", NODE_INDEX)
        self.assertIn("v26.13.1", answer)
        self.assertIn("Lithium", answer)
        self.assertIn("2026-11-10", answer)
        self.assertNotIn("26.13.0", answer)
        self.assertNotIn("Krypton", answer)
        self.assertEqual(evidence.url, "https://nodejs.org/dist/index.json")

    def test_node_latest_can_be_ahead_of_lts(self):
        answer, _ = node_fact("Node.js 最新稳定版", NODE_INDEX)
        self.assertIn("v27.1.0", answer)
        self.assertNotIn("alpha", answer)

    def test_other_questions_do_not_fetch(self):
        called = []
        self.assertIsNone(lookup_official_release(
            "TCP 和 UDP 有什么区别", fetch=lambda url: called.append(url)))
        self.assertIsNone(lookup_official_release(
            "比较 A 和 B", fetch=lambda url: called.append(url)))
        self.assertIsNone(lookup_official_release(
            "Python 最新版如何安装 pandas", fetch=lambda url: called.append(url)))
        self.assertIsNone(lookup_official_release(
            "Python 和 Node.js 的最新稳定版本分别是多少", fetch=lambda url: called.append(url)))
        self.assertEqual(called, [])

    def test_fetch_failure_leaves_the_search_answer_alone(self):
        self.assertIsNone(lookup_official_release(
            "Python 最新稳定版", fetch=lambda url: None))


if __name__ == "__main__":
    unittest.main()
