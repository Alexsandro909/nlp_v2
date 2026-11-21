import unittest

from paragraph_provenance.text import segment


class ReferenceSectionTests(unittest.TestCase):
    def test_wrapped_reference_lines_are_not_assessed(self):
        document = "\n".join([
            "Sports help students focus in class.",
            "References:",
            "Admin (2008). 10 Ways to Reduce School Stress. In: Everest. Retrieved July",
            "10, 2010, from ANON_URLPAGE-",
            "school- stress",
            "Brown, P. (n.d.). Combating Childhood Obesity With Physical Play",
            "Opportunities. In: PTO Today. Retrieved July 10, 2010, from",
            "/news/education/2010-04-14-letsmoveinschool15_ST_N.htm",
            "Exercise Physiology, vol. 8. Retrieved July 11, 2010, from",
            "My teacher later agreed with this view.",
        ])
        self.assertEqual(
            [block.kind for block in segment(document)],
            ["paragraph", "heading", *["reference entry"] * 7, "paragraph"],
        )

    def test_citation_markers_outside_a_references_section_stay_prose(self):
        document = ("I retrieved the book from the library.\nIn: the end it worked\n"
                    "Smith (2010) argued that uniforms help.")
        self.assertEqual([block.kind for block in segment(document)], ["paragraph"] * 3)


if __name__ == "__main__":
    unittest.main()
