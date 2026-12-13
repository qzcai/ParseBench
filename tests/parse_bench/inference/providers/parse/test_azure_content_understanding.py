import os
import unittest
from unittest.mock import patch

from parse_bench.inference.providers.parse.azure_content_understanding import (
    AzureContentUnderstandingProvider,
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
