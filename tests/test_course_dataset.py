import csv
import os
import tempfile
import unittest

from khmer_data.preprocessing import check_split_leakage, read_list


class CourseDatasetTests(unittest.TestCase):
    def test_reads_course_metadata_csv_and_prefixes_image_paths(self):
        with tempfile.TemporaryDirectory() as root:
            split_dir = os.path.join(root, "train")
            os.makedirs(split_dir)
            metadata = os.path.join(split_dir, "metadata.csv")
            with open(metadata, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
                writer.writeheader()
                writer.writerow({"file_name": "line.png", "text": "ក\u200b ខ"})

            self.assertEqual(read_list("train/metadata.csv", image_prefix="train", root=root), [(
                os.path.join("train", "line.png"), "ក ខ"
            )])

    def test_writer_split_allows_repeated_text_but_not_shared_images(self):
        check_split_leakage(
            check_text=False,
            train=[("train/a.png", "same text")],
            val=[("val/b.png", "same text")],
        )

        with self.assertRaisesRegex(ValueError, "1 shared images"):
            check_split_leakage(
                check_text=False,
                train=[("same.png", "first")],
                val=[("same.png", "second")],
            )

    def test_text_overlap_check_remains_enabled_by_default(self):
        with self.assertRaisesRegex(ValueError, "1 shared texts"):
            check_split_leakage(
                train=[("train/a.png", "same text")],
                val=[("val/b.png", "same text")],
            )


if __name__ == "__main__":
    unittest.main()
