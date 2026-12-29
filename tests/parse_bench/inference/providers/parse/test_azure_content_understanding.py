from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

from azure.ai.contentunderstanding.models import DocumentContent

from parse_bench.inference.providers.parse.azure_content_understanding import (
    AzureContentUnderstandingProvider,
    _build_layout_pages,
    _dehyphenate_prose,
    _fence_code_blocks,
    _normalize_atx_heading_hierarchy,
    _normalize_cjk_spacing,
    _normalize_prose_latex,
    _normalize_table_latex,
    _strip_mmi_html_comments,
    _table_value,
    _unwrap_figure_alt_text,
    _unwrap_layout_tables,
    render_content_markdown,
)


class AzureContentUnderstandingApiVersionTests(unittest.TestCase):
    def test_api_version_environment_overrides_pipeline_config_without_changing_defaults(self):
        environment = {
            "AZURE_CONTENT_UNDERSTANDING_ENDPOINT": "https://example.test",
            "AZURE_CONTENT_UNDERSTANDING_KEY": "test-key",
            "AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID": "prebuilt-layout",
        }
        for config, override, expected in (
            ({}, None, "2025-11-01"),
            ({"api_version": "2026-01-01-preview"}, None, "2026-01-01-preview"),
            ({"api_version": "2025-11-01"}, "2026-01-01-preview", "2026-01-01-preview"),
        ):
            with (
                self.subTest(config=config, override=override),
                patch.dict(os.environ, environment, clear=True),
                patch(
                    "parse_bench.inference.providers.parse.azure_content_understanding.ContentUnderstandingClient"
                ) as client,
            ):
                if override is not None:
                    os.environ["AZURE_CONTENT_UNDERSTANDING_API_VERSION"] = override
                AzureContentUnderstandingProvider("azure_content_understanding", config)
                self.assertEqual(client.call_args.kwargs["api_version"], expected)


class AzureContentUnderstandingNormalizationTests(unittest.TestCase):
    def test_table_value_expands_formula_placeholder_from_markdown_span(self):
        md = "<table><tr><td>Value</td><td>$x + y$</td></tr></table>"
        span_start = md.index("<td>$x + y$</td>")
        span_len = len("<td>$x + y$</td>")
        content = SimpleNamespace(markdown=md)
        table = SimpleNamespace(
            cells=[
                SimpleNamespace(content="Value", span=None),
                SimpleNamespace(content=":formula:", span=SimpleNamespace(offset=span_start, length=span_len)),
            ]
        )
        self.assertEqual(_table_value(content, table), "Value $x + y$")

    def test_build_layout_pages_splits_merged_barcode_paragraph_into_picture_items(self):
        content = DocumentContent(
            {
                "kind": "document",
                "markdown": ":barcode: :barcode:",
                "startPageNumber": 1,
                "endPageNumber": 1,
                "pages": [
                    {
                        "pageNumber": 1,
                        "width": 100.0,
                        "height": 200.0,
                        "barcodes": [
                            {
                                "kind": "QRCode",
                                "value": "A",
                                "source": "D(1,10,20,40,20,40,50,10,50)",
                                "span": {"offset": 0, "length": 9},
                            },
                            {
                                "kind": "QRCode",
                                "value": "B",
                                "source": "D(1,50,20,80,20,80,50,50,50)",
                                "span": {"offset": 10, "length": 9},
                            },
                        ],
                    }
                ],
                "paragraphs": [
                    {
                        "content": ":barcode: :barcode:",
                        "source": "D(1,10,20,80,20,80,50,10,50)",
                        "span": {"offset": 0, "length": 19},
                    }
                ],
                "tables": [],
                "figures": [],
            }
        )
        layout_pages = _build_layout_pages([content])
        self.assertEqual(len(layout_pages), 1)
        self.assertEqual([item.type for item in layout_pages[0].items], ["Picture", "Picture"])
        self.assertAlmostEqual(layout_pages[0].items[0].bbox.x, 0.1)
        self.assertAlmostEqual(layout_pages[0].items[1].bbox.x, 0.5)

    def test_normalize_table_latex_converts_symbols_and_preserves_currency(self):
        html_table = (
            "<table><tr>"
            "<td>$10\\mu\\mathrm{F}$</td>"
            "<td>$a_{x + t} \\pm 5\\%$</td>"
            "<td>Cost is $5 to $10</td>"
            "</tr></table>"
        )
        normalized = _normalize_table_latex(html_table)
        self.assertIn("<td>10μF</td>", normalized)
        self.assertIn("<td>ax+t ± 5%</td>", normalized)
        self.assertIn("<td>Cost is $5 to $10</td>", normalized)

    def test_strip_mmi_html_comments_unwraps_nested_page_furniture(self):
        header_md = '<!-- PageHeader: <!-- ImageUrl: "figures/1.1" -->ACME Corp -->'
        md = (
            f"{header_md}\n\n"
            '<!-- ImageUrl: "figures/1.2" -->\n'
            "<!-- Description: Chart caption -->\n"
            "Body text"
        )
        content = SimpleNamespace(
            markdown=md,
            paragraphs=[
                SimpleNamespace(
                    role="pageHeader",
                    span=SimpleNamespace(offset=0, length=len(header_md)),
                )
            ],
            hyperlinks=[],
        )
        rendered = render_content_markdown(content)
        self.assertNotIn("ImageUrl", rendered)
        self.assertNotIn("Description:", rendered)
        self.assertIn("ACME Corp", rendered)
        self.assertIn("Body text", rendered)
        self.assertEqual(_strip_mmi_html_comments("<!-- PageNumber: 12 -->"), " 12 ")

    def test_unwrap_figure_alt_text_respects_prose_threshold(self):
        self.assertEqual(_unwrap_figure_alt_text("![ **HDZ** ](figures/1.1)"), "![ **HDZ** ](figures/1.1)")
        long_alt = "![This is a multi-word prose paragraph accidentally captured as figure alt text.](figures/1.2)"
        unwrapped = _unwrap_figure_alt_text(long_alt)
        self.assertIn(
            "This is a multi-word prose paragraph accidentally captured as figure alt text.",
            unwrapped,
        )
        self.assertIn("![](figures/1.2)", unwrapped)

    def test_dehyphenate_prose_joins_soft_wraps_and_preserves_compounds(self):
        self.assertEqual(_dehyphenate_prose("impor-\ntant word"), "important word")
        self.assertEqual(_dehyphenate_prose("agent-to-\nagent protocol"), "agent-to-agent protocol")
        self.assertEqual(_dehyphenate_prose("intent-\ndriven system"), "intent-driven system")
        self.assertEqual(_dehyphenate_prose("well-\nknown fact"), "well-known fact")

    def test_normalize_cjk_spacing_merges_wraps_and_guards_bold_boundaries(self):
        self.assertEqual(_normalize_cjk_spacing("中文换\n行测试 文本"), "中文换行测试文本")
        self.assertEqual(_normalize_cjk_spacing("中文，\n测试"), "中文，测试")
        self.assertEqual(_normalize_cjk_spacing("**标题**\n正文内容"), "**标题**\n正文内容")

    def test_unwrap_layout_tables_handles_json_box_and_clause_table_only(self):
        truncated_json = (
            '<table><tr><td>{"formatVersion":"1.0", "vendor":"ACME", '
            '"product":"App", "version":"6.0", "host":"ws1",</td></tr></table>'
        )
        unwrapped_json = _unwrap_layout_tables(truncated_json)
        self.assertIn("```json\n", unwrapped_json)
        self.assertIn('"formatVersion":"1.0"', unwrapped_json)

        clause_table = (
            "<table>"
            "<tr><td>1. Scope</td><td>1.1</td><td>Initial scope text.</td></tr>"
            "<tr><td>2. Payment</td><td>2.1</td><td>Payment due in 30 days.</td></tr>"
            "</table>"
        )
        unwrapped_clause = _unwrap_layout_tables(clause_table)
        self.assertIn("## **1. Scope**", unwrapped_clause)
        self.assertIn("1.1 Initial scope text.", unwrapped_clause)

        real_table = "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>A</td><td>1</td></tr></table>"
        self.assertEqual(_unwrap_layout_tables(real_table), real_table)

    def test_normalize_prose_latex_converts_chem_scripts_and_mathrm(self):
        self.assertEqual(_normalize_prose_latex(r"Gas $\mathrm{CO}_2$ and $10\mathrm{m}^2$"), "Gas CO<sub>2</sub> and 10m<sup>2</sup>")
        self.assertEqual(_normalize_prose_latex(r"Equation $x = \mathrm{max}(a, b)$"), r"Equation $x = \text{max}(a, b)$")

    def test_normalize_atx_heading_hierarchy_aligns_dotted_outline_by_majority(self):
        md = (
            "## **2 Appointment of assessors**\n\n"
            "### **2.1 First**\n\n"
            "### **2.2 Second**\n\n"
            "### **2.3 Third**\n\n"
            "## **2.4 Fourth**\n"
        )
        aligned = _normalize_atx_heading_hierarchy(md)
        self.assertIn("## **2 Appointment of assessors**", aligned)
        self.assertIn("### **2.4 Fourth**", aligned)

    def test_fence_code_blocks_fences_pure_python_fortran_and_cpp_signatures(self):
        py_page = "\n".join(
            [
                "import os",
                "import sys",
                "# Helper",
                "def greet(name):",
                '    print(f"hello {**name**}")',
                "    **if** name:",
                "        **return** len(name)",
                "    **return** 0",
                "x = len('abc')",
                "**12**",
            ]
        )
        fenced_py = _fence_code_blocks(py_page)
        self.assertTrue(fenced_py.startswith("```python\n"))
        self.assertIn("    if name:", fenced_py)
        self.assertIn('    print(f"hello {name}")', fenced_py)
        self.assertTrue(fenced_py.endswith("\n```\n\n**12**"))

        cpp_prose = "Intro paragraph.\n\nparallel.initialize(int n,int m);\n\nFollowing text."
        fenced_cpp = _fence_code_blocks(cpp_prose)
        self.assertIn("```cpp\nparallel.initialize(int n, int m);\n```", fenced_cpp)

