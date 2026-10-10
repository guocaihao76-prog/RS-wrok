import unittest
from pathlib import Path

from scripts.plot_parameter_psnr_tradeoff import load_plot_data, render_figure


ROOT = Path(__file__).resolve().parents[1]


class ParameterPsnrTradeoffTests(unittest.TestCase):
    def test_load_plot_data_extracts_all_learned_methods(self) -> None:
        points = load_plot_data(ROOT / "_paper_openxml3" / "tables.json")

        self.assertEqual(len(points), 10)
        ours = next(point for point in points if point.name == "EBSFFormer")
        self.assertEqual(ours.params_m, 14.80)
        self.assertEqual(ours.average_psnr, 32.2898)
        self.assertTrue(ours.is_ours)

    def test_render_figure_creates_png_and_pdf(self) -> None:
        points = load_plot_data(ROOT / "_paper_openxml3" / "tables.json")
        output_dir = ROOT / "figures" / "test-output"

        png_path, pdf_path = render_figure(points, output_dir)

        self.assertTrue(png_path.is_file())
        self.assertTrue(pdf_path.is_file())


if __name__ == "__main__":
    unittest.main()
