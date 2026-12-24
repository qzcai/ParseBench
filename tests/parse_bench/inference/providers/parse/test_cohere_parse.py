import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz
import httpx
from PIL import Image

from parse_bench.inference.pipelines import get_pipeline
from parse_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from parse_bench.inference.providers.parse.cohere_parse import CohereParseProvider
from parse_bench.schemas.pipeline_io import InferenceRequest
from parse_bench.schemas.product import ProductType


class CohereParseTests(unittest.TestCase):
    def test_entra_pdf_pages_and_markdown_normalization(self):
        markdowns = ["# First\n\n| A | B |\n|---|---|\n| 1 | 2 |", "# Second"]
        responses = [
            {"pages": [{"markdown": {"content": text}}], "meta": {"billed_units": {"pages": 1}}} for text in markdowns
        ]
        client = Mock()
        client.post.side_effect = [httpx.Response(200, json=body) for body in responses]
        credential = Mock()
        credential.get_token.side_effect = [Mock(token="token-1"), Mock(token="token-2")]
        pipeline = get_pipeline("cohere_parse_v5_markdown")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                {
                    "COHERE_AUTH_MODE": "default",
                    "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                    "COHERE_MODEL_GROUP": "test-group",
                },
                clear=True,
            ),
            patch("azure.identity.DefaultAzureCredential", return_value=credential) as default_credential,
            patch("httpx.Client") as client_class,
        ):
            path = Path(directory) / "document.pdf"
            with fitz.open() as pdf:
                pdf.new_page(width=72, height=144)
                pdf.new_page(width=144, height=72)
                pdf.save(path)
            client_class.return_value.__enter__.return_value = client
            provider = CohereParseProvider("cohere_parse", pipeline.config)
            raw = provider.run_inference(
                pipeline,
                InferenceRequest(
                    example_id="two-pages",
                    source_file_path=str(path),
                    product_type=ProductType.PARSE,
                ),
            )
            result = provider.normalize(raw)

        default_credential.assert_called_once_with(exclude_managed_identity_credential=True)
        self.assertEqual(credential.get_token.call_count, 2)
        credential.get_token.assert_called_with("https://ml.azure.com/.default")
        for index, call in enumerate(client.post.call_args_list):
            self.assertEqual(call.args, ("https://example.test/v2/parse",))
            self.assertEqual(call.kwargs["headers"]["Authorization"], f"Bearer token-{index + 1}")
            self.assertEqual(call.kwargs["headers"]["azureml-model-group"], "test-group")
            payload = call.kwargs["json"]
            self.assertEqual(payload["model"], "parse-v5.0")
            self.assertEqual(payload["output_format"], "markdown")
            self.assertEqual(payload["document"]["type"], "image_url")
            prefix, encoded = payload["document"]["image_url"].split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                self.assertEqual(image.size, [(150, 300), (300, 150)][index])
        self.assertEqual(len(result.output.pages), 2)
        self.assertIn("<table>", result.output.markdown)
        self.assertLess(result.output.markdown.index("# First"), result.output.markdown.index("# Second"))
        self.assertEqual(result.output.layout_pages, [])
        self.assertNotIn("cost_usd", raw.raw_output)
        self.assertNotIn("token-", raw.model_dump_json())
        self.assertEqual(raw.raw_output["pages_billed"], 2)

    def test_cli_auth_and_native_image(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                {
                    "COHERE_AUTH_MODE": "azure_cli",
                    "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                },
                clear=True,
            ),
            patch("azure.identity.AzureCliCredential") as cli_credential,
        ):
            provider = CohereParseProvider("cohere_parse")
            path = Path(directory) / "page.jpg"
            Image.new("RGB", (37, 51)).save(path)
            images = provider._render_pages(path)
            self.assertEqual(images[0].size, (37, 51))
            cli_credential.assert_called_once_with()

    def test_api_key_pipeline_retains_raw_generation(self):
        with patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}, clear=True):
            pipeline = get_pipeline("cohere_parse_v5")
            provider = CohereParseProvider("cohere_parse", pipeline.config)
            client = Mock()
            client.post.return_value = httpx.Response(200, json={"pages": [{"raw_generation": "# Original"}]})
            text, _ = provider._parse_page(client, Image.new("RGB", (1, 1)))
        self.assertEqual(text, "# Original")
        self.assertEqual(client.post.call_args.kwargs["json"]["output_format"], "raw_generation")
        self.assertEqual(client.post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")

    def test_invalid_page_is_not_a_successful_empty_output(self):
        bodies = [{}, {"pages": []}, {"pages": [{}]}, {"pages": [{"markdown": {"content": None}}]}]
        with patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}, clear=True):
            provider = CohereParseProvider("cohere_parse", {"output_format": "markdown"})
            for body in bodies:
                with self.subTest(body=body):
                    client = Mock()
                    client.post.return_value = httpx.Response(200, json=body)
                    with self.assertRaises(ProviderPermanentError):
                        provider._parse_page(client, Image.new("RGB", (1, 1)))

    def test_http_failure_classification(self):
        with patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}, clear=True):
            provider = CohereParseProvider("cohere_parse", {"rate_limit_retries": 0})
            for status, error in [
                (401, ProviderConfigError),
                (403, ProviderConfigError),
                (429, ProviderRateLimitError),
                (500, ProviderTransientError),
                (400, ProviderPermanentError),
            ]:
                with self.subTest(status=status):
                    client = Mock()
                    client.post.return_value = httpx.Response(status, text="failure")
                    with self.assertRaises(error):
                        provider._parse_page(client, Image.new("RGB", (1, 1)))

    def test_retry_refreshes_entra_token(self):
        with (
            patch.dict(
                "os.environ",
                {
                    "COHERE_AUTH_MODE": "azure_cli",
                    "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                },
                clear=True,
            ),
            patch("azure.identity.AzureCliCredential") as cli_credential,
            patch("time.sleep"),
        ):
            provider = CohereParseProvider("cohere_parse")
            client = Mock()
            client.post.side_effect = [
                httpx.Response(429),
                httpx.Response(200, json={"pages": [{"raw_generation": "ok"}]}),
            ]
            provider._parse_page(client, Image.new("RGB", (1, 1)))
            self.assertEqual(cli_credential.return_value.get_token.call_count, 2)

    def test_401_refreshes_entra_token_once(self):
        with (
            patch.dict(
                "os.environ",
                {
                    "COHERE_AUTH_MODE": "azure_cli",
                    "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                },
                clear=True,
            ),
            patch("azure.identity.AzureCliCredential") as cli_credential,
        ):
            cli_credential.return_value.get_token.side_effect = [Mock(token="expired"), Mock(token="fresh")]
            provider = CohereParseProvider("cohere_parse")
            client = Mock()
            client.post.side_effect = [
                httpx.Response(401, text="expired"),
                httpx.Response(200, json={"pages": [{"raw_generation": "ok"}]}),
            ]
            text, _ = provider._parse_page(client, Image.new("RGB", (1, 1)))
            self.assertEqual(text, "ok")
            self.assertEqual(cli_credential.return_value.get_token.call_count, 2)
            self.assertEqual(
                [call.kwargs["headers"]["Authorization"] for call in client.post.call_args_list],
                ["Bearer expired", "Bearer fresh"],
            )

    def test_oversized_pdf_is_proportionally_capped_below_pixel_limit(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}, clear=True),
        ):
            path = Path(directory) / "oversized.pdf"
            with fitz.open() as pdf:
                # At 150 DPI this would be 8000 x 8000 = 64,000,000 pixels (> 50M).
                pdf.new_page(width=3840, height=3840)
                pdf.save(path)
            provider = CohereParseProvider("cohere_parse")
            images = provider._render_pages(path)
            self.assertEqual(len(images), 1)
            width, height = images[0].size
            self.assertLessEqual(width * height, 50_000_000)
            self.assertAlmostEqual(width / height, 1.0, places=2)

    def test_missing_endpoint_and_invalid_auth_fail_early(self):
        for environment, message in [
            ({"COHERE_AUTH_MODE": "default"}, "COHERE_API_ENDPOINT"),
            ({"COHERE_AUTH_MODE": "other"}, "COHERE_AUTH_MODE"),
            ({}, "COHERE_API_KEY"),
        ]:
            with self.subTest(environment=environment), patch.dict("os.environ", environment, clear=True):
                with self.assertRaisesRegex(ProviderConfigError, message):
                    CohereParseProvider("cohere_parse")
