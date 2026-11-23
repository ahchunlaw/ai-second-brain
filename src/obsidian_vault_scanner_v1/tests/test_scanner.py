import tempfile
import unittest
from pathlib import Path

from vault_scanner.scanner import scan_vault, parse_frontmatter, extract_links


class ScannerTests(unittest.TestCase):
    def test_frontmatter(self):
        metadata, warning = parse_frontmatter("---\ntitle: Test\ntags:\n  - python\n---\nBody")
        self.assertIsNone(warning)
        self.assertEqual(metadata["title"], "Test")

    def test_wikilinks_and_embeds(self):
        links = extract_links("See [[Note|alias]] and ![[image.png]] and [[Other#Heading]].")
        self.assertEqual(len(links), 3)
        self.assertEqual(links[0]["target"], "Note")
        self.assertTrue(links[1]["is_embed"])
        self.assertEqual(links[2]["target"], "Other")

    def test_scan_categories_and_skip_obsidian(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Vault"
            (root / "Projects").mkdir(parents=True)
            (root / "Inbox").mkdir()
            (root / ".obsidian").mkdir()
            (root / "Projects" / "Project A.md").write_text("# Project A\nSee [[Other]].", encoding="utf-8")
            (root / "Inbox" / "Quick.md").write_text("A quick note.", encoding="utf-8")
            (root / ".obsidian" / "hidden.md").write_text("Do not scan.", encoding="utf-8")
            result = scan_vault(root)
            self.assertEqual(result["summary"]["note_count"], 2)
            categories = {n["filename"]: n["current_bucket"] for n in result["notes"]}
            self.assertEqual(categories["Project A.md"], "Projects")
            self.assertEqual(categories["Quick.md"], "Inbox")


if __name__ == "__main__":
    unittest.main()
