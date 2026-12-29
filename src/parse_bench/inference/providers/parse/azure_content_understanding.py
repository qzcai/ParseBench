"""Provider for Azure AI Content Understanding (PARSE).

Azure Content Understanding is the successor to (and distinct from) Azure
Document Intelligence. It is a multimodal generative AI service that extracts
structured insights from unstructured content — documents, images, audio, and
video — using Azure's language, vision, and speech models. This provider uses its
document analysis capability (OCR, layout, and tables).

Uses the official ``azure-ai-contentunderstanding`` SDK (mirroring the
``azure_document_intelligence`` provider). Raw document bytes are submitted via
``begin_analyze_binary``; the returned ``AnalysisResult`` is persisted with
``as_dict()`` and, on ``normalize``, reconstructed into the SDK's typed
``AnalysisResult`` model so markdown/pages/layout are read via typed attribute
access rather than raw-dict digging.

Auth/config (env var or ``base_config`` key):
  * ``AZURE_CONTENT_UNDERSTANDING_KEY`` / ``api_key`` (``AzureKeyCredential``)
  * ``AZURE_CONTENT_UNDERSTANDING_ENDPOINT`` / ``endpoint``
  * ``AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID`` / ``analyzer_id``
  * ``AZURE_CONTENT_UNDERSTANDING_API_VERSION`` / ``api_version``
    (environment overrides config; default ``2025-11-01``)
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.ai.contentunderstanding.models import (
    AnalysisContent,
    AnalysisResult,
    DocumentContent,
    DocumentFigure,
    DocumentParagraph,
    DocumentTable,
)
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import AzureError

from parse_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from parse_bench.inference.providers.registry import register_provider
from parse_bench.schemas.parse_output import (
    LayoutItemIR,
    LayoutSegmentIR,
    PageIR,
    ParseLayoutPageIR,
    ParseOutput,
)
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from parse_bench.schemas.product import ProductType

logger = logging.getLogger(__name__)

# Default GA API version for Azure Content Understanding.
_DEFAULT_API_VERSION = "2025-11-01"

# Content Understanding paragraph role -> Canonical17 label string.
# Mirrors the Azure DI mapping so layout cross-eval is consistent across the two
# Azure providers.
CU_LABEL_MAP: dict[str, str] = {
    "title": "Title",
    "sectionHeading": "Section-header",
    "pageHeader": "Page-header",
    "pageFooter": "Page-footer",
    "footnote": "Footnote",
}

# Default label for paragraphs without a recognized role.
_DEFAULT_PARAGRAPH_LABEL = "Text"

# Virtual page dimension for coordinate conversion; CU polygons are normalized to
# [0,1] via the page's own inch dimensions, so this value cancels out (kept for
# parity with the Azure DI provider).
_VIRTUAL_PAGE_DIM = 1000.0

_PAGE_FURNITURE_ROLES = frozenset({"pageHeader", "pageFooter", "pageNumber"})

_MULTILINE_BOLD_RE = re.compile(
    r"(?:\A|(?<=[\r\n]))[ \t]*\*\*(?P<body>(?:(?!\*\*).)+?)\*\*[ \t]*(?=[\r\n]|\Z)",
    re.DOTALL,
)
_ESCAPED_LIST_MARKER_RE = re.compile(r"(?:\A|(?<=[\r\n]))[ \t]*(?:>[ \t]*)*\d+(?P<escape>\\)\.(?=[ \t\r\n]|\Z)")
_SUPERSCRIPT_MARKDOWN_RE = re.compile(r"<\s*(?:sup|sub)\b", re.IGNORECASE)
_BARCODE_TOKEN_RE = re.compile(r"\s*:barcode:\s*")

_MMI_HTML_COMMENT_RE = re.compile(r"<!--\s*(?:ImageUrl|Description)\s*:.*?-->", re.IGNORECASE | re.DOTALL)
_PAGE_FURNITURE_COMMENT_RE = re.compile(
    r"<!--\s*Page(?:Header|Footer|Number)\s*:\s*(.*?)\s*-->",
    re.IGNORECASE | re.DOTALL,
)
_NON_PROSE_BLOCK_RE = re.compile(
    r"<table\b[^>]*>.*?</table>|```.*?```|~~~.*?~~~|\$\$.*?\$\$",
    re.IGNORECASE | re.DOTALL,
)
_SOFT_HYPHEN_WRAP_RE = re.compile(
    r"(?<![A-Za-z\u00C0-\u00FF0-9/\\@:.])"
    r"(?P<chained>(?:[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF]+-)*)"
    r"(?P<prefix>[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF]{2,})"
    r"(?P<hyph>[-\u00AD\u2010\u2011])[ \t]*(?:\r\n|\r|\n)[ \t]*"
    r"(?P<suffix>[a-z\u00DF-\u00F6\u00F8-\u00FF]{2,})"
)
_KEEP_HYPHEN_PREFIXES = frozenset({
    "self", "non", "well", "high", "low", "full", "half", "long", "short",
    "cross", "anti", "multi", "semi", "vice", "all", "mid", "part", "out",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "on", "off", "in", "up", "down",
    "co", "ex", "e", "x", "t", "u",
})
_COMPOUND_HYPHEN_SUFFIXES = frozenset({
    "based", "driven", "aware", "specific", "oriented", "aligned", "focused",
    "related", "free", "wide", "term", "scale", "level", "time", "style",
    "side", "prem", "only", "line", "hand", "way", "rate", "size", "cost",
    "risk", "made", "up", "down", "out", "off", "back",
})
_KEEP_HYPHEN_SUFFIXES = frozenset({
    "and", "or", "nor", "to", "of", "in", "on", "at", "by", "for", "with", "from", "as",
})
_HAN_KANA_CHAR = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af\u3040-\u30ff]"
_CJK_PUNCT_CHAR = r"[\u3000-\u3002\u3008-\u3011\u3014-\u3015\uff01\uff08\uff09\uff0c\uff1a\uff1b\uff1f]"
_HAN_KANA_CHAR_RE = re.compile(_HAN_KANA_CHAR)
_CJK_PUNCT_CHAR_RE = re.compile(_CJK_PUNCT_CHAR)
_CJK_INTRALINE_SPACE_RE = re.compile(
    rf"(?<={_HAN_KANA_CHAR}) (?={_HAN_KANA_CHAR})"
    rf"|(?<={_HAN_KANA_CHAR}) (?={_CJK_PUNCT_CHAR})"
    rf"|(?<={_CJK_PUNCT_CHAR}) (?={_HAN_KANA_CHAR})"
)
_STRUCTURAL_LINE_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]|[-*+][ \t]|\d+[.)][ \t]|>|\*\*[^*\r\n]+\*\*[ \t]*$)")
_FIGURE_ALT_RE = re.compile(r"!\[(?P<alt>[^\]]+)\]\((?P<url>figures/[^)]+)\)")
_MARKDOWN_INLINE_EMPHASIS_RE = re.compile(r"[*_`]+")
_ATX_HEADING_LINE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<hashes>#{1,6})(?P<sep>[ \t]+)(?P<body>.+?)(?P<eol>\r?\n|\Z)$")
_NON_CODE_TABLE_BLOCK_RE = re.compile(
    r"<table\b[^>]*>.*?</table>|```.*?```|~~~.*?~~~",
    re.IGNORECASE | re.DOTALL,
)
_DOTTED_OUTLINE_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)+)\.?(?:\s|$)")
_SIMPLE_INT_OUTLINE_RE = re.compile(r"^(?P<num>[1-9]\d?)\.\s+\S")
_DOTTED_PARENT_INT_RE = re.compile(r"^(?P<num>[1-9]\d?)\.?\s+\S")
_UPPER_ALPHA_OUTLINE_RE = re.compile(r"^[A-Z]\.\s+\S")
_ROMAN_OUTLINE_RE = re.compile(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+\S")
_HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HTML_TD_ONLY_RE = re.compile(r"<td\b([^>]*)>(.*?)</td>", re.IGNORECASE | re.DOTALL)
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_STRIP_TAGS_RE = re.compile(r"<[^>]+>")
_JSON_KV_PAIR_RE = re.compile(r'"[A-Za-z_][A-Za-z0-9_.-]*"\s*:\s*(?:"[^"]*"|-?\d|true|false|null|\[|\{)')
_CLAUSE_SECTION_TITLE_RE = re.compile(r"^\d+\.\s+[A-Za-z]")
_CLAUSE_SUBNUM_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?(?:\s|$)")
_PYTHON_CODE_LINE_RE = re.compile(
    r"^(?:In\s*\[\s*\d*\s*\]:|def\s+\w+\(|class\s+\w+|import\s+\w+|from\s+\w+\s+import\b"
    r"|self\.\w+\s*=|print\s*\(|(?:if|elif|for|while|with|try|except|else)\b.*:\s*$"
    r"|#\s*\S|\w+(?:\.\w+)*\s*=\s*(?:sorted|len|list|dict|set|str|int|float|\w+\())"
)
_PYTHON_EMPH_KW_RE = re.compile(
    r"\*\*((?:for|in|if|elif|else|not|and|or|def|class|return|import|from|try|except|with|while|None|True|False):?(?:\s+(?:in|not))?)\*\*"
)
_PYTHON_EMPH_COMMENT_RE = re.compile(r"(?m)^([ \t]*)\*(#[^*\r\n]+)\*([ \t]*)$")
_PYTHON_EMPH_INTERP_RE = re.compile(r"\{\*\*([A-Za-z_][\w.]*)\*\*\}|\{\*\*([A-Za-z_][\w.]*)\}\*\*")
_FORTRAN_KEYWORD_LINE_RE = re.compile(
    r"^(?:(?:SUBROUTINE|FUNCTION|PROGRAM|COMMON|DIMENSION|IMPLICIT|INTEGER|REAL|DOUBLE PRECISION)\b"
    r"|FORMAT\s*\(|WRITE\s*\(\s*\d|READ\s*\(\s*\d|IF\s*\([^)]*\.(?:LT|GT|EQ|NE|LE|GE|AND|OR)\."
    r"|DO\s+\d+\s+[A-Z]\w*\s*=|RETURN\s*$|END\s*$|CONTINUE\s*$)"
)
_FORTRAN_STRONG_LINE_RE = re.compile(r"^(?:SUBROUTINE|COMMON|DIMENSION|FORMAT\s*\()")
_FORTRAN_ANY_LINE_RE = re.compile(r"^(?:C(?:\s|$)|\d+\s*$|[A-Z][A-Z0-9]*\s*[=\-])")
_CPP_TYPED_SIG_LINE_RE = re.compile(
    r"^[ \t]*[A-Za-z_]\w*(?:(?:\.|::|->)[A-Za-z_]\w+)+\s*\("
    r"(?:const\s+)?(?:int|float|double|char|bool|void|long|short|size_t|std::\w+)\s+[A-Za-z_]\w*"
    r"(?:\s*,\s*(?:const\s+)?(?:int|float|double|char|bool|void|long|short|size_t|std::\w+)\s+[A-Za-z_]\w*)*"
    r"\)\s*;\s*$"
)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^[ \t]*\*?\*?(?:Page\s+)?\d+(?:\s*/\s*\d+)?\*?\*?[ \t]*$", re.IGNORECASE)
_PROSE_LATEX_RE = re.compile(r"(?<!\\)\$\$(?P<block>.+?)(?<!\\)\$\$|(?<!\\)\$(?!\$)(?P<inline>[^$\r\n]{1,500}?)(?<!\\)\$(?!\$)", re.DOTALL)
_MATHRM_CMD_RE = re.compile(r"\\mathrm\s*\{([^{}]*)\}")
_SIMPLE_UNIT_SCRIPT_RE = re.compile(r"^(?:[0-9.,]+\s*)?(?:m|cm|mm|km|ft|in|yd)\^\{?[23]\}?$")
_SIMPLE_CHEM_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_{}^()\[\]/\s]+$")
_HTML_SCRIPT_BRACE_RE = re.compile(r"([_^])\s*\{([^{}]+)\}")
_HTML_SCRIPT_SINGLE_RE = re.compile(r"([_^])([A-Za-z0-9])")

_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_HTML_TABLE_CELL_RE = re.compile(r"(<(?:td|th)\b[^>]*>)(.*?)(</(?:td|th)>)", re.IGNORECASE | re.DOTALL)
_LATEX_WRAPPER_CMD_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|operatorname|text|textbf|textit|textrm|underline|overline|bar|hat|tilde|vec|dot|ddot)\s*\{([^{}]*)\}"
)
_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_LATEX_SCRIPT_BRACE_RE = re.compile(r"[_^]\s*\{([^{}]*)\}")
_LATEX_SCRIPT_SINGLE_RE = re.compile(r"[_^]([A-Za-z0-9+\-])")
_LATEX_CMD_TOKEN_RE = re.compile(r"\\([A-Za-z]+)|\\([^A-Za-z\s])")

_LATEX_SYMBOL_MAP: dict[str, str] = {
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "div": "÷",
    "cdot": "·",
    "ast": "*",
    "star": "*",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "equiv": "≡",
    "sim": "~",
    "simeq": "≃",
    "propto": "∝",
    "infty": "∞",
    "circ": "°",
    "degree": "°",
    "parallel": "‖",
    "perp": "⊥",
    "angle": "∠",
    "partial": "∂",
    "nabla": "∇",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "cap": "∩",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "upmu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "left": "",
    "right": "",
    "big": "",
    "Big": "",
    "bigg": "",
    "Bigg": "",
    "quad": " ",
    "qquad": " ",
    "enspace": " ",
    "thinspace": " ",
}
_LATEX_PUNCT_MAP: dict[str, str] = {
    "%": "%",
    "$": "$",
    "&": "&",
    "_": "_",
    "#": "#",
    "{": "{",
    "}": "}",
    ",": " ",
    ";": " ",
    ":": " ",
    "!": "",
}


@register_provider("azure_content_understanding")
class AzureContentUnderstandingProvider(Provider):
    """Provider for Azure AI Content Understanding PARSE (official SDK)."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        """Initialize the provider.

        :param provider_name: Name of the provider
        :param base_config: Optional configuration with:
            - ``api_key``: Content Understanding API key
              (defaults to ``AZURE_CONTENT_UNDERSTANDING_KEY`` env var)
            - ``endpoint``: Content Understanding endpoint URL
              (defaults to ``AZURE_CONTENT_UNDERSTANDING_ENDPOINT`` env var)
            - ``api_version``: REST API version (default: ``2025-11-01``);
              ``AZURE_CONTENT_UNDERSTANDING_API_VERSION`` overrides this value.
            - ``analyzer_id``: Analyzer to use (defaults to
              ``AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID``)
        """
        super().__init__(provider_name, base_config)

        # Get API key and endpoint
        self._api_key = self.base_config.get("api_key") or os.getenv("AZURE_CONTENT_UNDERSTANDING_KEY")
        self._endpoint = self.base_config.get("endpoint") or os.getenv("AZURE_CONTENT_UNDERSTANDING_ENDPOINT")

        if not self._api_key:
            raise ProviderConfigError(
                "Azure Content Understanding API key is required. "
                "Set AZURE_CONTENT_UNDERSTANDING_KEY environment variable "
                "or pass api_key in base_config."
            )
        if not self._endpoint:
            raise ProviderConfigError(
                "Azure Content Understanding endpoint is required. "
                "Set AZURE_CONTENT_UNDERSTANDING_ENDPOINT environment variable "
                "or pass endpoint in base_config."
            )

        self._api_version = os.getenv("AZURE_CONTENT_UNDERSTANDING_API_VERSION") or self.base_config.get(
            "api_version", _DEFAULT_API_VERSION
        )
        self._analyzer_id = self.base_config.get("analyzer_id") or os.getenv("AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID")
        if not self._analyzer_id:
            raise ProviderConfigError(
                "Azure Content Understanding analyzer ID is required. "
                "Set AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID environment variable "
                "or pass analyzer_id in base_config."
            )

        # Initialize the SDK client (mirrors the azure_document_intelligence provider).
        self._client = ContentUnderstandingClient(
            endpoint=self._endpoint,
            credential=AzureKeyCredential(self._api_key),
            api_version=self._api_version,
        )

    def _analyze(self, pdf_path: Path) -> dict[str, Any]:
        """Read the document, analyze it via the SDK, and return wire-shape JSON.

        Owns the full service call (read bytes -> analyze -> attach ``_config``),
        mirroring the ``azure_document_intelligence`` provider's ``_parse_pdf``.
        """
        if not pdf_path.exists():
            raise ProviderPermanentError(f"PDF file not found: {pdf_path}")

        pdf_bytes = pdf_path.read_bytes()
        try:
            poller = self._client.begin_analyze_binary(
                self._analyzer_id,
                pdf_bytes,
                content_type="application/octet-stream",
            )
            result = poller.result()
        except AzureError as e:
            # Classify as transient (retryable) or permanent. HttpResponseError (a
            # subclass) carries a structured ``status_code`` for HTTP failures;
            # plain AzureError (e.g. a dropped connection) has none, so the word
            # keywords catch code-less transport errors.
            message = f"Content Understanding analyze failed: {e}"
            status_code = getattr(e, "status_code", None)
            transient_status_codes = (408, 429, 500, 502, 503, 504)
            transient_keywords = (
                "timeout",
                "timed out",
                "network",
                "connection",
                "temporarily",
                "throttl",
                "rate limit",
            )
            if status_code in transient_status_codes or any(k in message.lower() for k in transient_keywords):
                raise ProviderTransientError(message) from e
            raise ProviderPermanentError(message) from e

        # Persist the camelCase wire JSON; ``normalize`` reconstructs the typed
        # ``AnalysisResult`` model from it.
        raw_output = result.as_dict()
        raw_output["_config"] = {
            "analyzer_id": self._analyzer_id,
            "api_version": self._api_version,
        }
        return raw_output

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError(
                f"AzureContentUnderstandingProvider only supports PARSE product type, got {request.product_type}"
            )

        started_at = datetime.now()
        try:
            raw_output = self._analyze(Path(request.source_file_path))
        except (ProviderPermanentError, ProviderTransientError, ProviderConfigError):
            raise
        except Exception as e:  # noqa: BLE001 - non-SDK failure (e.g. file read)
            raise ProviderPermanentError(f"Unexpected error during inference: {e}") from e

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=latency_ms,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.PARSE:
            raise ProviderPermanentError(
                f"AzureContentUnderstandingProvider only supports PARSE product type, got {raw_result.product_type}"
            )

        # Reconstruct the SDK's typed model from the persisted wire JSON so we read
        # markdown/pages/layout via typed attribute access instead of dict digging.
        result = AnalysisResult(raw_result.raw_output)
        contents = result.contents or []

        # Reuse each content's normalized markdown for the document and per-page IR.
        content_markdown = [render_content_markdown(c) for c in contents]

        # Full-document markdown = concatenation of per-content markdown blocks.
        markdown = "\n\n".join(md for md in content_markdown if md).strip()

        # Coarse per-page IR (markdown is document-level; page_index from content range).
        pages: list[PageIR] = []
        for c, md in zip(contents, content_markdown, strict=True):
            start = int(getattr(c, "start_page_number", None) or 1)
            pages.append(PageIR(page_index=max(start - 1, 0), markdown=md))

        layout_pages = _build_layout_pages(contents)

        output = ParseOutput(
            task_type="parse",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=pages,
            layout_pages=layout_pages,
            markdown=markdown,
        )

        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw_result.raw_output,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _to_normalized_bbox(
    source: str | None,
    page_dims: dict[int, tuple[float, float]],
) -> tuple[int, float, float, float, float]:
    if not source:
        raise ValueError("CU element has no source region")

    regions = source.split(";")
    if len(regions) > 1:
        logger.warning("CU source has %d regions; using the first: %s", len(regions), source)

    encoded = regions[0]
    if not encoded.startswith("D(") or not encoded.endswith(")"):
        raise ValueError(f"Malformed CU source region: {source}")
    try:
        values = [float(value) for value in encoded[2:-1].split(",")]
    except ValueError as error:
        raise ValueError(f"Malformed CU source region: {source}") from error
    if len(values) < 9:
        raise ValueError(f"Malformed CU source region: {source}")

    page_number = int(values[0])
    xs = values[1:9:2]
    ys = values[2:9:2]
    x_min, y_min, x_max, y_max = min(xs), min(ys), max(xs), max(ys)
    page_width, page_height = page_dims.get(page_number, (1.0, 1.0))
    return (
        page_number,
        x_min / page_width if page_width > 0 else 0.0,
        y_min / page_height if page_height > 0 else 0.0,
        (x_max - x_min) / page_width if page_width > 0 else 0.0,
        (y_max - y_min) / page_height if page_height > 0 else 0.0,
    )


def _normalized_vertical_bounds(
    source: str | None,
    page_dims: dict[int, tuple[float, float]],
    page_angles: dict[int, float],
) -> tuple[int, float, float]:
    page_number, x, y, width, height = _to_normalized_bbox(source, page_dims)
    angle = math.radians(page_angles.get(page_number, 0.0))
    sin_angle, cos_angle = math.sin(angle), math.cos(angle)
    # Project each centered corner onto the reading-direction vertical axis.
    vertical_positions = [
        0.5 - sin_angle * (point_x - 0.5) + cos_angle * (point_y - 0.5)
        for point_x, point_y in (
            (x, y),
            (x + width, y),
            (x, y + height),
            (x + width, y + height),
        )
    ]
    return page_number, min(vertical_positions), max(vertical_positions)


def _parse_element_reference(reference: str) -> tuple[str, int]:
    """Parse ``/<element-type>/<index>`` into its typed components."""
    if not reference.startswith("/"):
        raise ValueError(f"Invalid CU element reference: {reference}")
    parts = reference.removeprefix("/").split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid CU element reference: {reference}")
    try:
        index = int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid CU element reference: {reference}") from None
    return parts[0], index


@dataclass(frozen=True)
class CULayoutItem:
    element_type: str
    element_index: int
    page_number: int
    item: LayoutItemIR


def _build_paragraph(
    index: int,
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> CULayoutItem:
    paragraph = list(content.paragraphs or [])[index]
    page_number, x, y, width, height = _to_normalized_bbox(paragraph.source, page_dims)
    label = CU_LABEL_MAP.get(paragraph.role, _DEFAULT_PARAGRAPH_LABEL)
    if paragraph.role == "pageNumber":
        label = "Page-header" if y + height / 2 < 0.5 else "Page-footer"
    segment = LayoutSegmentIR(
        x=x,
        y=y,
        w=width,
        h=height,
        confidence=1.0,
        label=label,
    )
    return CULayoutItem(
        element_type="paragraphs",
        element_index=index,
        page_number=page_number,
        item=LayoutItemIR(
            type="text",
            md=_paragraph_markdown(content, paragraph),
            value=paragraph.content or "",
            bbox=segment,
            layout_segments=[segment],
        ),
    )


def _build_table(
    index: int,
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> list[CULayoutItem]:
    table = list(content.tables or [])[index]
    page_number, x, y, width, height = _to_normalized_bbox(table.source, page_dims)
    segment = LayoutSegmentIR(
        x=x,
        y=y,
        w=width,
        h=height,
        confidence=1.0,
        label="Table",
    )
    content_items = [
        item
        for cell in table.cells or []
        for reference in (cell.elements or [])
        for item in _build_layout_item(reference, content, page_dims)
    ]
    caption_items = [
        item
        for reference in (table.caption.elements or [] if table.caption else [])
        for item in _build_layout_item(reference, content, page_dims)
    ]
    footnote_items = [
        item
        for footnote in table.footnotes or []
        for reference in footnote.elements or []
        for item in _build_layout_item(reference, content, page_dims)
    ]

    table_item = CULayoutItem(
        element_type="tables",
        element_index=index,
        page_number=page_number,
        item=LayoutItemIR(
            type="table",
            value=_table_value(content, table),
            bbox=segment,
            layout_segments=[segment],
        ),
    )

    caption_before = not content_items or (
        caption_items and caption_items[0].element_index < content_items[0].element_index
    )
    footnote_before = not content_items or (
        footnote_items and footnote_items[0].element_index < content_items[0].element_index
    )

    items = [table_item]
    items.extend(caption_items if caption_before else [])
    items.extend(footnote_items if footnote_before else [])
    items.extend(content_items)
    items.extend(caption_items if not caption_before else [])
    items.extend(footnote_items if not footnote_before else [])
    return items


def _build_figure(
    index: int,
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> list[CULayoutItem]:
    figure = list(content.figures or [])[index]
    paragraphs = list(content.paragraphs or [])
    texts = [
        paragraphs[paragraph_index].content
        for reference in dict.fromkeys(figure.elements or [])
        for element_type, paragraph_index in [_parse_element_reference(reference)]
        if element_type == "paragraphs" and paragraphs[paragraph_index].content
    ]
    page_number, x, y, width, height = _to_normalized_bbox(figure.source, page_dims)
    segment = LayoutSegmentIR(
        x=x,
        y=y,
        w=width,
        h=height,
        confidence=1.0,
        label="Picture",
    )
    content_items = [
        item for reference in figure.elements or [] for item in _build_layout_item(reference, content, page_dims)
    ]
    caption_items = [
        item
        for reference in (figure.caption.elements or [] if figure.caption else [])
        for item in _build_layout_item(reference, content, page_dims)
    ]
    footnote_items = [
        item
        for footnote in figure.footnotes or []
        for reference in footnote.elements or []
        for item in _build_layout_item(reference, content, page_dims)
    ]

    caption_before = not content_items or (
        caption_items and caption_items[0].element_index < content_items[0].element_index
    )
    footnote_before = not content_items or (
        footnote_items and footnote_items[0].element_index < content_items[0].element_index
    )

    figure_item = CULayoutItem(
        element_type="figures",
        element_index=index,
        page_number=page_number,
        item=LayoutItemIR(
            type="image",
            value=" ".join(texts) if texts else getattr(figure.caption, "content", None) or "",
            bbox=segment,
            layout_segments=[segment],
        ),
    )
    items = [figure_item]
    items.extend(caption_items if caption_before else [])
    items.extend(footnote_items if footnote_before else [])
    items.extend(content_items)
    items.extend(caption_items if not caption_before else [])
    items.extend(footnote_items if not footnote_before else [])
    return items


def _build_section(
    index: int,
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> list[CULayoutItem]:
    section = list(content.sections or [])[index]
    items: list[CULayoutItem] = []
    for reference in section.elements or []:
        items.extend(_build_layout_item(reference, content, page_dims))
    return items


def _build_layout_item(
    reference: str,
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> list[CULayoutItem]:
    element_type, index = _parse_element_reference(reference)
    collection = getattr(content, element_type, None)
    if collection is None or index < 0 or index >= len(collection):
        raise ValueError(f"CU element reference out of range: {reference}")
    if element_type == "paragraphs":
        return [_build_paragraph(index, content, page_dims)]
    if element_type == "tables":
        return _build_table(index, content, page_dims)
    if element_type == "figures":
        return _build_figure(index, content, page_dims)
    return _build_section(index, content, page_dims)


def _insert_page_furniture(
    items: list[CULayoutItem],
    content: DocumentContent,
    page_dims: dict[int, tuple[float, float]],
) -> None:
    referenced_paragraphs = {item.element_index for item in items if item.element_type == "paragraphs"}
    for index, paragraph in enumerate(content.paragraphs or []):
        if paragraph.role not in _PAGE_FURNITURE_ROLES or index in referenced_paragraphs:
            continue
        position = 0
        while position < len(items):
            item = items[position]
            if item.element_type == "paragraphs" and item.element_index >= index:
                break
            position += 1
        items.insert(position, _build_paragraph(index, content, page_dims))


def _build_layout_pages(contents: list[AnalysisContent]) -> list[ParseLayoutPageIR]:
    """Build layout_pages from CU paragraphs/tables/figures for layout cross-eval.

    Reads the SDK's typed ``DocumentContent`` model directly. Groups elements by
    page using the source-polygon page index and converts CU polygon coordinates
    (page units) into normalized [0,1] ``LayoutSegmentIR`` entries.
    """
    # Only document contents carry pages/paragraphs/tables/figures.
    document_contents = [c for c in contents if isinstance(c, DocumentContent)]

    page_items: dict[int, list[LayoutItemIR]] = defaultdict(list)
    page_headers: dict[int, list[str]] = defaultdict(list)
    page_footers: dict[int, list[str]] = defaultdict(list)
    page_numbers: dict[int, list[str]] = defaultdict(list)

    for content in document_contents:
        page_dims = {
            int(page.page_number or 1): (
                float(page.width or 1.0),
                float(page.height or 1.0),
            )
            for page in content.pages or []
        }
        page_angles = {int(page.page_number or 1): float(page.angle or 0.0) for page in content.pages or []}
        page_content_bounds: dict[int, tuple[float, float]] = {}
        for paragraph in content.paragraphs or []:
            if paragraph.role in _PAGE_FURNITURE_ROLES:
                continue
            page_number, top, bottom = _normalized_vertical_bounds(
                paragraph.source,
                page_dims,
                page_angles,
            )
            if page_number in page_content_bounds:
                content_top, content_bottom = page_content_bounds[page_number]
                page_content_bounds[page_number] = min(content_top, top), max(content_bottom, bottom)
            else:
                page_content_bounds[page_number] = top, bottom
        paragraph_labels: dict[int, str] = {}
        # Preserve roles explicitly conveyed by figure/table associations.
        elements: list[DocumentFigure | DocumentTable] = [*(content.figures or []), *(content.tables or [])]
        for element in elements:
            for label, associations in (
                ("Caption", [element.caption] if element.caption else []),
                ("Footnote", element.footnotes or []),
            ):
                for association in associations:
                    for reference in association.elements or []:
                        element_type, index = _parse_element_reference(reference)
                        if element_type == "paragraphs":
                            paragraph_labels.setdefault(index, label)

        if not content.sections:
            logger.warning("CU document content has no sections; using paragraph order")
            layout_items = [
                _build_paragraph(index, content, page_dims) for index, _ in enumerate(content.paragraphs or [])
            ]
        else:
            # Build the top level section (index 0), which contains all elements in reading order.
            layout_items = _build_layout_item("/sections/0", content, page_dims)

            # Insert remaining page furniture paragraphs (headers/footers/page numbers)
            _insert_page_furniture(layout_items, content, page_dims)

        page_barcodes = {
            int(page.page_number or 1): list(page.barcodes or [])
            for page in content.pages or []
        }
        for item in layout_items:
            if item.element_type != "paragraphs":
                page_items[item.page_number].append(item.item)
                continue
            paragraph = list(content.paragraphs or [])[item.element_index]
            # CU emits standalone barcodes as paragraphs; treat them as Picture items.
            if item.item.value.strip() == ":barcode:":
                item.item.type = "Picture"
                item.item.value = ""
                item.item.md = ""
                for segment in item.item.layout_segments:
                    segment.label = "Picture"
                page_items[item.page_number].append(item.item)
                continue
            # When a barcode is merged into a text paragraph, emit matching page
            # barcodes as Picture items and strip the :barcode: placeholder token.
            if ":barcode:" in item.item.value:
                matched_barcodes = _matching_barcode_items(
                    paragraph, page_barcodes.get(item.page_number, []), page_dims
                )
                for barcode_item in matched_barcodes:
                    page_items[item.page_number].append(barcode_item)
                item.item.value = _BARCODE_TOKEN_RE.sub(" ", item.item.value).strip()
                if item.item.md:
                    item.item.md = _BARCODE_TOKEN_RE.sub(" ", item.item.md).strip()
                if matched_barcodes and not item.item.value:
                    continue
            page_items[item.page_number].append(item.item)
            if item.element_index in paragraph_labels:
                for segment in item.item.layout_segments:
                    segment.label = paragraph_labels[item.element_index]
            if paragraph.role == "pageNumber":
                page_number, top, bottom = _normalized_vertical_bounds(
                    paragraph.source,
                    page_dims,
                    page_angles,
                )
                if page_number in page_content_bounds:
                    content_top, content_bottom = page_content_bounds[page_number]
                    label = "Page-header" if (top + bottom) / 2 < (content_top + content_bottom) / 2 else "Page-footer"
                    for segment in item.item.layout_segments:
                        segment.label = label
            if item.item.bbox.label == "Page-header" and item.item.value:
                page_headers[item.page_number].append(item.item.value)
            elif item.item.bbox.label == "Page-footer" and item.item.value:
                page_footers[item.page_number].append(item.item.value)
            if paragraph.role == "pageNumber" and item.item.value:
                page_numbers[item.page_number].append(item.item.value)

    return [
        ParseLayoutPageIR(
            page_number=page_num,
            width=_VIRTUAL_PAGE_DIM,
            height=_VIRTUAL_PAGE_DIM,
            page_header_markdown="\n".join(page_headers[page_num]),
            page_footer_markdown="\n".join(page_footers[page_num]),
            printed_page_number="\n".join(page_numbers[page_num]),
            items=page_items[page_num],
        )
        for page_num in sorted(page_items)
    ]


def _apply_markdown_edits(md: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply edits right-to-left, keeping the first of any overlapping spans."""
    last_start = len(md)

    # A larger end offset comes first. For equal ends, the smaller start offset
    # puts the parent span before a nested span.
    ordered = sorted(edits, key=lambda edit: (edit[1], -edit[0]), reverse=True)
    for start, stop, replacement in ordered:
        if stop > last_start:
            logger.warning(
                "skipping_overlapping_cu_markdown_edit: span=[%d, %d)",
                start,
                stop,
            )
            continue

        md = md[:start] + replacement + md[stop:]
        last_start = start

    return md


def _multiline_bold_edits(paragraph_markdown: str, start: int, edits: list[tuple[int, int, str]]) -> None:
    if re.search(r"[`\\<>]|~~~", paragraph_markdown):
        return
    for match in _MULTILINE_BOLD_RE.finditer(paragraph_markdown):
        body = match.group("body")
        if any(not line.strip() for line in re.split(r"\r\n|\r|\n", body)):
            continue
        offset = start + match.start("body")
        for boundary in re.finditer(r"[ \t]*(?:\r\n|\r|\n)[ \t]*", body):
            edits.append((offset + boundary.start(), offset + boundary.end(), " "))


def _ordered_list_marker_edits(paragraph_markdown: str, start: int, edits: list[tuple[int, int, str]]) -> None:
    """Unescape line-leading ordered-list markers within a paragraph."""
    for match in _ESCAPED_LIST_MARKER_RE.finditer(paragraph_markdown):
        escape = start + match.start("escape")
        edits.append((escape, escape + 1, ""))


def _paragraph_markdown_edits(
    paragraph_markdown: str,
    role: str | None,
    start: int,
) -> list[tuple[int, int, str]]:
    edits: list[tuple[int, int, str]] = []
    if role in _PAGE_FURNITURE_ROLES:
        # Strip inner MMI figure comments first so nested comments inside
        # PageHeader/Footer/Number do not truncate the outer comment match.
        cleaned = _MMI_HTML_COMMENT_RE.sub("", paragraph_markdown)
        replacement = _PAGE_FURNITURE_COMMENT_RE.sub(r"\1", cleaned).strip()
        if replacement:
            replacement = f" {replacement} "
        edits.append((start, start + len(paragraph_markdown), replacement))
    else:
        _multiline_bold_edits(paragraph_markdown, start, edits)
        _ordered_list_marker_edits(paragraph_markdown, start, edits)
    return edits


def _matching_barcode_items(
    paragraph: DocumentParagraph,
    barcodes: list[Any],
    page_dims: dict[int, tuple[float, float]],
) -> list[LayoutItemIR]:
    """Build Picture items for barcodes whose span falls within ``paragraph``."""
    p_span = paragraph.span
    if p_span is None or not barcodes:
        return []
    p_start = int(p_span.offset)
    p_end = p_start + int(p_span.length)
    matched: list[LayoutItemIR] = []
    for barcode in barcodes:
        b_span = getattr(barcode, "span", None)
        b_source = getattr(barcode, "source", None)
        if b_span is None or not b_source:
            continue
        b_start = int(b_span.offset)
        b_end = b_start + int(b_span.length)
        if b_start < p_end and b_end > p_start:
            _, x, y, width, height = _to_normalized_bbox(b_source, page_dims)
            segment = LayoutSegmentIR(x=x, y=y, w=width, h=height, confidence=1.0, label="Picture")
            matched.append(
                LayoutItemIR(
                    type="Picture",
                    value="",
                    md="",
                    bbox=segment,
                    layout_segments=[segment],
                )
            )
    return matched


def _table_value(
    content: DocumentContent,
    table: DocumentTable,
) -> str:
    """Join table cell text, using cell markdown for cells containing ``:formula:``."""
    markdown = content.markdown or ""
    parts: list[str] = []
    for cell in table.cells or []:
        text = cell.content or ""
        if not text:
            continue
        if ":formula:" in text and cell.span is not None and markdown:
            offset = int(cell.span.offset)
            length = int(cell.span.length)
            if 0 <= offset and length >= 0 and offset + length <= len(markdown):
                cell_md = markdown[offset : offset + length]
                cell_md = re.sub(r"<[^>]+>", "", cell_md).strip()
                if cell_md:
                    parts.append(cell_md)
                    continue
        parts.append(text)
    return " ".join(parts)


def _paragraph_markdown(
    content: DocumentContent,
    paragraph: DocumentParagraph,
) -> str:
    span = paragraph.span
    markdown = content.markdown or ""
    if span is None or not markdown:
        return ""

    offset = int(span.offset)
    length = int(span.length)
    if offset < 0 or length < 0 or offset + length > len(markdown):
        raise ValueError(f"Invalid CU markdown span: offset={offset}, length={length}")
    paragraph_markdown = markdown[offset : offset + length]
    has_formula = ":formula:" in (paragraph.content or "")
    if not has_formula and not _SUPERSCRIPT_MARKDOWN_RE.search(paragraph_markdown):
        return ""

    edits = _paragraph_markdown_edits(paragraph_markdown, paragraph.role, 0)
    return _apply_markdown_edits(paragraph_markdown, edits)


def _latex_math_to_plain(expr: str) -> str:
    """Convert a LaTeX math expression inside an HTML table cell to plain Unicode text."""
    text = expr.strip()
    if not text:
        return ""
    # Replace degree superscripts first so ^\circ / ^{\circ} become ° cleanly.
    text = re.sub(r"\^\s*\{\s*\\(?:circ|degree)\s*\}|\^\s*\\(?:circ|degree)\b", "°", text)

    # Replace known symbol/punctuation commands BEFORE unwrapping \mathrm{}/\mathbf{}
    # so tokens like 10\mu\mathrm{F} become 10μF rather than concatenating into \muF.
    def _replace_known_cmd(match: re.Match[str]) -> str:
        word = match.group(1)
        if word is not None:
            return _LATEX_SYMBOL_MAP[word] if word in _LATEX_SYMBOL_MAP else match.group(0)
        punct = match.group(2)
        return _LATEX_PUNCT_MAP.get(punct, punct)

    text = _LATEX_CMD_TOKEN_RE.sub(_replace_known_cmd, text)

    # Iteratively unwrap nested formatting wrappers, fractions, roots, and scripts.
    for _ in range(4):
        prev = text
        text = _LATEX_FRAC_RE.sub(r"\1/\2", text)
        text = _LATEX_SQRT_RE.sub(r"√(\1)", text)
        text = _LATEX_WRAPPER_CMD_RE.sub(r"\1", text)
        text = _LATEX_SCRIPT_BRACE_RE.sub(
            lambda m: re.sub(r"\s*([+-])\s*", r"\1", m.group(1)),
            text,
        )
        if text == prev:
            break
    text = _LATEX_SCRIPT_SINGLE_RE.sub(r"\1", text)

    def _replace_remaining_cmd(match: re.Match[str]) -> str:
        word = match.group(1)
        if word is not None:
            return _LATEX_SYMBOL_MAP.get(word, word)
        punct = match.group(2)
        return _LATEX_PUNCT_MAP.get(punct, punct)

    text = _LATEX_CMD_TOKEN_RE.sub(_replace_remaining_cmd, text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"[ \t]+", " ", text).strip()
    # Compact single-letter algebraic binary expressions (e.g. "x + t" -> "x+t").
    text = re.sub(r"\b([A-Za-z]) ([+-]) ([A-Za-z])\b", r"\1\2\3", text)
    return text


def _is_table_inline_latex(inner: str) -> bool:
    """Return True if single-dollar ``$inner$`` in a table cell is LaTeX rather than currency."""
    if not inner or inner != inner.strip():
        return False
    if re.search(r"[\\^_{}]", inner):
        return True
    # Avoid treating paired currency amounts (e.g. "$5B | $10B", "$0 - $300,000") as math.
    if "|" in inner or inner[0].isdigit():
        return False
    return len(inner) <= 24 and bool(re.fullmatch(r"[A-Za-z0-9+\-*/=<>()\[\].,:%'\s]+", inner))


def _replace_table_cell_math(body: str) -> str:
    """Replace display (``$$...$$``) and inline LaTeX (``$...$``) in a table cell body.

    Scans ``$`` delimiters left-to-right so that rejecting a currency ``$`` (such as
    ``$1MM - $\\leq$ $2MM``) advances to the next ``$`` instead of skipping over a
    subsequent math span.
    """
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        pos = body.find("$", i)
        if pos == -1:
            out.append(body[i:])
            break
        out.append(body[i:pos])
        if pos + 1 < n and body[pos + 1] == "$":
            close = body.find("$$", pos + 2)
            if close != -1:
                out.append(_latex_math_to_plain(body[pos + 2 : close]))
                i = close + 2
                continue
            out.append("$$")
            i = pos + 2
            continue
        close = body.find("$", pos + 1)
        if close != -1 and (close + 1 >= n or body[close + 1] != "$"):
            inner = body[pos + 1 : close]
            if _is_table_inline_latex(inner):
                out.append(_latex_math_to_plain(inner))
                i = close + 1
                continue
        out.append("$")
        i = pos + 1
    return "".join(out)


def _normalize_table_latex(md: str) -> str:
    """Convert LaTeX math spans inside HTML ``<table>`` cells to plain Unicode text."""
    if "<table" not in md.lower() or "$" not in md:
        return md

    def _replace_cell(match: re.Match[str]) -> str:
        body = match.group(2)
        if "$" not in body:
            return match.group(0)
        return f"{match.group(1)}{_replace_table_cell_math(body)}{match.group(3)}"

    def _replace_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        if "$" not in table_html:
            return table_html
        return _HTML_TABLE_CELL_RE.sub(_replace_cell, table_html)

    return _HTML_TABLE_BLOCK_RE.sub(_replace_table, md)


def _strip_mmi_html_comments(md: str) -> str:
    """Remove SyncCore MMI ``ImageUrl`` / ``Description`` comments and unwrap residual furniture comments."""
    if "<!--" not in md:
        return md
    md = _MMI_HTML_COMMENT_RE.sub("", md)
    # Unwrap any PageHeader/Footer/Number comments wrapping figure elements that
    # were not represented as furniture paragraphs in ``content.paragraphs``.
    md = _PAGE_FURNITURE_COMMENT_RE.sub(lambda m: f" {m.group(1).strip()} " if m.group(1).strip() else "", md)
    # Collapse runs of 3+ blank lines that comment removal can leave behind.
    return re.sub(r"(?:[ \t]*\r?\n){3,}", "\n\n", md)


def _unwrap_figure_alt_text(text: str) -> str:
    """Surface prose-length OCR text trapped inside CU figure alt attributes."""
    if "![" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        alt = match.group("alt").strip()
        url = match.group("url")
        if not alt:
            return match.group(0)
        plain = re.sub(r"\s+", " ", _MARKDOWN_INLINE_EMPHASIS_RE.sub("", alt)).strip()
        if len(plain.split()) < 5 and len(plain) < 40:
            return match.group(0)
        return f"\n\n{alt}\n\n![]({url})\n\n"

    return _FIGURE_ALT_RE.sub(_replace, text)


def _dehyphenate_prose(text: str) -> str:
    """Rejoin soft line-wrap hyphenated words in prose while preserving true compounds."""
    def _join(match: re.Match[str]) -> str:
        chained = match.group("chained")
        prefix = match.group("prefix")
        hyph = match.group("hyph")
        suffix = match.group("suffix")
        if hyph == "\u00ad":
            return f"{chained}{prefix}{suffix}"
        low_prefix = prefix.lower()
        low_suffix = suffix.lower()
        if low_prefix.startswith(("http", "www")) or low_suffix in _KEEP_HYPHEN_SUFFIXES:
            return match.group(0)
        if chained or low_prefix in _KEEP_HYPHEN_PREFIXES or low_suffix in _COMPOUND_HYPHEN_SUFFIXES:
            return f"{chained}{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    return _SOFT_HYPHEN_WRAP_RE.sub(_join, text)


def _normalize_cjk_spacing(text: str) -> str:
    """Remove line-wrap newlines and spurious spaces between Han/Kana characters and CJK punctuation."""
    lines = text.splitlines(keepends=True)
    if len(lines) > 1:
        merged: list[str] = []
        i = 0
        while i < len(lines):
            cur = lines[i]
            while i + 1 < len(lines):
                nxt = lines[i + 1]
                cur_body = cur.rstrip("\r\n")
                nxt_body = nxt.lstrip(" \t")
                last_ch = cur_body.rstrip(" \t")[-1:] if cur_body else ""
                first_ch = nxt_body[:1] if nxt_body else ""
                last_hk = bool(_HAN_KANA_CHAR_RE.match(last_ch))
                first_hk = bool(_HAN_KANA_CHAR_RE.match(first_ch))
                last_cp = bool(_CJK_PUNCT_CHAR_RE.match(last_ch))
                first_cp = bool(_CJK_PUNCT_CHAR_RE.match(first_ch))
                if (
                    cur_body
                    and nxt_body
                    and not _STRUCTURAL_LINE_RE.match(cur_body)
                    and not _STRUCTURAL_LINE_RE.match(nxt_body)
                    and not cur_body.rstrip(" \t").endswith("**")
                    and not nxt_body.startswith("**")
                    and ((last_hk and (first_hk or first_cp)) or (last_cp and first_hk))
                ):
                    cur = cur_body.rstrip(" \t") + nxt_body
                    i += 1
                else:
                    break
            merged.append(cur)
            i += 1
        text = "".join(merged)
    return _CJK_INTRALINE_SPACE_RE.sub("", text)


def _unwrap_layout_tables(md: str) -> str:
    """Convert non-tabular HTML ``<table>`` wrappers (1x1 JSON boxes & borderless legal clauses)."""
    if "<table" not in md.lower():
        return md

    def _cell_plain(cell_html: str) -> str:
        text = _HTML_BR_RE.sub("\n", cell_html)
        text = _HTML_STRIP_TAGS_RE.sub("", text)
        return html.unescape(text).strip()

    def _replace_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        # Never touch genuine tables with column headers (<th>).
        if re.search(r"<th\b", table_html, re.IGNORECASE):
            return table_html
        rows = _HTML_ROW_RE.findall(table_html)
        if not rows:
            return table_html

        # 1. Single-cell 1x1 JSON code box (complete or page-truncated) -> fenced ```json block.
        if len(rows) == 1:
            tds = _HTML_TD_ONLY_RE.findall(rows[0])
            if len(tds) == 1:
                body = _cell_plain(tds[0][1])
                b_start = body.find("{")
                if b_start != -1:
                    is_json_box = False
                    b_end = body.rfind("}")
                    if b_end > b_start:
                        try:
                            parsed = json.loads(body[b_start : b_end + 1])
                        except ValueError:
                            parsed = None
                        is_json_box = isinstance(parsed, dict) and len(parsed) >= 2
                    if not is_json_box and len(_JSON_KV_PAIR_RE.findall(body[b_start:])) >= 4:
                        is_json_box = True
                    if is_json_box:
                        return f"\n\n```json\n{body}\n```\n\n"
            return table_html

        # 2. Borderless numbered-clause layout table (e.g. col0 "16. Payment" + col1 "16.1").
        parsed_rows: list[list[tuple[str, str]]] = []
        col0_titles = 0
        col1_subnums = 0
        for row_html in rows:
            tds = _HTML_TD_ONLY_RE.findall(row_html)
            if not tds or len(tds) > 3:
                return table_html
            cells = [(attrs, _cell_plain(body)) for attrs, body in tds]
            parsed_rows.append(cells)
            c0 = cells[0][1]
            if _CLAUSE_SECTION_TITLE_RE.match(c0):
                col0_titles += 1
                if len(cells) >= 2 and _CLAUSE_SUBNUM_RE.match(cells[1][1]):
                    col1_subnums += 1
            elif _CLAUSE_SUBNUM_RE.match(c0):
                # Continuation row under a rowspan in column 0.
                col1_subnums += 1

        if col0_titles >= 2 and col1_subnums >= 2:
            blocks: list[str] = []
            for cells in parsed_rows:
                c0 = cells[0][1]
                if _CLAUSE_SECTION_TITLE_RE.match(c0):
                    blocks.append(f"## **{c0}**")
                    rest = " ".join(c[1] for c in cells[1:] if c[1]).strip()
                    if rest:
                        blocks.append(rest)
                else:
                    line = " ".join(c[1] for c in cells if c[1]).strip()
                    if line:
                        blocks.append(line)
            return "\n\n" + "\n\n".join(blocks) + "\n\n"

        return table_html

    return _HTML_TABLE_BLOCK_RE.sub(_replace_table, md)


def _simple_chem_math_to_html(inner: str) -> str | None:
    """Convert simple inline upright chemical/unit subscript-superscript LaTeX to HTML."""
    raw = inner.strip()
    if not raw or ("_" not in raw and "^" not in raw):
        return None
    has_mathrm = r"\mathrm" in raw
    is_unit = bool(_SIMPLE_UNIT_SCRIPT_RE.match(raw))
    if not has_mathrm and not is_unit:
        return None
    unwrapped = raw
    for _ in range(3):
        nxt = _MATHRM_CMD_RE.sub(r"\1", unwrapped)
        if nxt == unwrapped:
            break
        unwrapped = nxt
    # Reject any remaining LaTeX commands or math operators (=, +, -, <, >, etc.).
    if "\\" in unwrapped or not _SIMPLE_CHEM_ALLOWED_RE.match(unwrapped):
        return None

    def _script_to_html(match: re.Match[str]) -> str:
        tag = "sub" if match.group(1) == "_" else "sup"
        val = match.group(2).strip()
        return f"<{tag}>{val}</{tag}>"

    out = unwrapped
    for _ in range(3):
        nxt = _HTML_SCRIPT_BRACE_RE.sub(_script_to_html, out)
        if nxt == out:
            break
        out = nxt
    out = _HTML_SCRIPT_SINGLE_RE.sub(_script_to_html, out)
    out = out.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", out).strip()


def _normalize_prose_latex(md: str) -> str:
    """Normalize prose LaTeX outside tables/code blocks: simple chemical/unit scripts & \\mathrm->\\text."""
    if "$" not in md:
        return md

    def _replace_math(match: re.Match[str]) -> str:
        block = match.group("block")
        if block is not None:
            if r"\mathrm" not in block:
                return match.group(0)
            return f"$${_MATHRM_CMD_RE.sub(r'\\text{\1}', block)}$$"
        inline = match.group("inline")
        chem = _simple_chem_math_to_html(inline)
        if chem is not None:
            return chem
        if r"\mathrm" in inline:
            return f"${_MATHRM_CMD_RE.sub(r'\\text{\1}', inline)}$"
        return match.group(0)

    parts: list[str] = []
    last = 0
    for match in _NON_CODE_TABLE_BLOCK_RE.finditer(md):
        if match.start() > last:
            parts.append(_PROSE_LATEX_RE.sub(_replace_math, md[last : match.start()]))
        parts.append(match.group(0))
        last = match.end()
    if last < len(md):
        parts.append(_PROSE_LATEX_RE.sub(_replace_math, md[last:]))
    return "".join(parts)


def _normalize_atx_heading_hierarchy(md: str) -> str:
    """Align inconsistent ATX heading levels across numbered/lettered outline siblings."""
    if "#" not in md:
        return md

    # Collect ATX headings only in prose segments (outside tables and code fences).
    segments: list[tuple[bool, str]] = []
    last = 0
    for match in _NON_CODE_TABLE_BLOCK_RE.finditer(md):
        if match.start() > last:
            segments.append((True, md[last : match.start()]))
        segments.append((False, match.group(0)))
        last = match.end()
    if last < len(md):
        segments.append((True, md[last:]))

    seg_lines: list[list[str]] = [text.splitlines(keepends=True) if is_prose else [text] for is_prose, text in segments]

    # Record (seg_idx, line_idx, level, plain_title, match) for every ATX heading.
    headings: list[tuple[int, int, int, str, re.Match[str]]] = []
    for si, (is_prose, _) in enumerate(segments):
        if not is_prose:
            continue
        for li, line in enumerate(seg_lines[si]):
            m = _ATX_HEADING_LINE_RE.match(line)
            if not m:
                continue
            plain = _MARKDOWN_INLINE_EMPHASIS_RE.sub("", m.group("body")).strip()
            headings.append((si, li, len(m.group("hashes")), plain, m))

    if len(headings) < 2:
        return md

    new_levels: dict[tuple[int, int], int] = {}

    def _majority_level(levels: list[int]) -> int:
        counts: dict[int, int] = {}
        for lvl in levels:
            counts[lvl] = counts.get(lvl, 0) + 1
        # Highest count wins; break ties toward the shallower (smaller) level.
        return min(counts, key=lambda lvl: (-counts[lvl], lvl))

    # 1. Dotted numeric hierarchy (e.g. 4.1.2.3 vs 4.1.2.3.1, or 2 vs 2.1..2.6).
    dotted_entries: list[tuple[tuple[int, int], int, int, str]] = []
    dotted_roots: set[str] = set()
    for si, li, level, plain, _ in headings:
        dm = _DOTTED_OUTLINE_RE.match(plain)
        if dm:
            parts = dm.group("num").split(".")
            dotted_entries.append(((si, li), level, len(parts), parts[0]))
            dotted_roots.add(parts[0])
    if len(dotted_entries) >= 2:
        # Include matching single-integer parent headings ("2 Title" or "2. Title") alongside "2.1 ...".
        for si, li, level, plain, _ in headings:
            key = (si, li)
            if any(k == key for k, _, _, _ in dotted_entries):
                continue
            im = _DOTTED_PARENT_INT_RE.match(plain)
            if im and im.group("num") in dotted_roots:
                dotted_entries.append((key, level, 1, im.group("num")))
        depths = sorted({depth for _, _, depth, _ in dotted_entries})
        if len(depths) >= 2:
            shallowest_levels = [lvl for _, lvl, depth, _ in dotted_entries if depth == depths[0]]
            base_level = _majority_level(shallowest_levels)
            depth_to_level = {d: min(6, base_level + rank) for rank, d in enumerate(depths)}
            for key, _, depth, _ in dotted_entries:
                new_levels[key] = depth_to_level[depth]
        elif len({lvl for _, lvl, _, _ in dotted_entries}) >= 2:
            target = _majority_level([lvl for _, lvl, _, _ in dotted_entries])
            for key, _, _, _ in dotted_entries:
                new_levels[key] = target

    # 2. Same-family top-level sibling markers (A./B./C., 11./12./13., I./II./III.).
    for family_re in (_UPPER_ALPHA_OUTLINE_RE, _SIMPLE_INT_OUTLINE_RE, _ROMAN_OUTLINE_RE):
        family_items = [
            ((si, li), level)
            for si, li, level, plain, _ in headings
            if (si, li) not in new_levels and family_re.match(plain)
        ]
        if len(family_items) >= 2 and len({lvl for _, lvl in family_items}) >= 2:
            target = _majority_level([lvl for _, lvl in family_items])
            for key, _ in family_items:
                new_levels[key] = target

    if not new_levels:
        return md

    for si, li, _, _, m in headings:
        target = new_levels.get((si, li))
        if target is not None and target != len(m.group("hashes")):
            seg_lines[si][li] = f"{m.group('indent')}{'#' * target}{m.group('sep')}{m.group('body')}{m.group('eol')}"

    return "".join("".join(lines) for lines in seg_lines)


def _normalize_prose_markdown(md: str) -> str:
    """Apply prose-only normalizations outside tables, code blocks, and display math."""
    parts: list[str] = []
    last = 0
    for match in _NON_PROSE_BLOCK_RE.finditer(md):
        if match.start() > last:
            segment = md[last : match.start()]
            segment = _unwrap_figure_alt_text(segment)
            segment = _dehyphenate_prose(segment)
            segment = _normalize_cjk_spacing(segment)
            parts.append(segment)
        parts.append(match.group(0))
        last = match.end()
    if last < len(md):
        segment = md[last:]
        segment = _unwrap_figure_alt_text(segment)
        segment = _dehyphenate_prose(segment)
        segment = _normalize_cjk_spacing(segment)
        parts.append(segment)
    return "".join(parts)


def _fence_code_blocks(md: str) -> str:
    """Wrap unmistakably pure source-code pages and typed C/C++ declarations in fenced code blocks."""
    if "```" in md or "~~~" in md:
        return md

    # 1. Pure Python or Fortran source-code pages (zero tables, high language syntax density).
    if "<table" not in md.lower():
        lines = md.splitlines()
        # Separate leading/trailing standalone page-number lines so they stay outside the code fence.
        start_idx = 0
        while start_idx < len(lines) and (not lines[start_idx].strip() or _STANDALONE_PAGE_NUM_RE.match(lines[start_idx])):
            start_idx += 1
        end_idx = len(lines)
        while end_idx > start_idx and (not lines[end_idx - 1].strip() or _STANDALONE_PAGE_NUM_RE.match(lines[end_idx - 1])):
            end_idx -= 1

        body_lines = lines[start_idx:end_idx]
        non_empty = [re.sub(r"\*\*|\*", "", l).strip() for l in body_lines if l.strip()]
        if len(non_empty) >= 8:
            py_hits = sum(1 for l in non_empty if _PYTHON_CODE_LINE_RE.match(l))
            if py_hits >= 6 and py_hits / len(non_empty) >= 0.65:
                code_body = "\n".join(body_lines)
                code_body = _PYTHON_EMPH_COMMENT_RE.sub(r"\1\2\3", code_body)
                code_body = _PYTHON_EMPH_KW_RE.sub(r"\1", code_body)
                code_body = _PYTHON_EMPH_INTERP_RE.sub(lambda m: f"{{{m.group(1) or m.group(2)}}}", code_body)
                # Strip italic emphasis around inline comments after Jupyter prompts ("In [ ]: # *...*").
                code_body = re.sub(r"(?m)(#[ \t]*)\*([^*\r\n]+)\*", r"\1\2", code_body)
                prefix = "\n".join(lines[:start_idx]).rstrip()
                suffix = "\n".join(lines[end_idx:]).strip()
                parts = [p for p in (prefix, f"```python\n{code_body}\n```", suffix) if p]
                return "\n\n".join(parts)

            f_kw = sum(1 for l in non_empty if _FORTRAN_KEYWORD_LINE_RE.match(l))
            if f_kw >= 6 and any(_FORTRAN_STRONG_LINE_RE.match(l) for l in non_empty):
                f_code = sum(1 for l in non_empty if _FORTRAN_KEYWORD_LINE_RE.match(l) or _FORTRAN_ANY_LINE_RE.match(l))
                if f_code / len(non_empty) >= 0.70:
                    code_body = "\n".join(body_lines).replace(r"\*", "*")
                    prefix = "\n".join(lines[:start_idx]).rstrip()
                    suffix = "\n".join(lines[end_idx:]).strip()
                    parts = [p for p in (prefix, f"```fortran\n{code_body}\n```", suffix) if p]
                    return "\n\n".join(parts)

    # 2. Standalone typed C/C++ method declaration lines in prose (outside tables).
    def _fence_cpp_lines(segment: str) -> str:
        out_lines: list[str] = []
        changed = False
        for line in segment.splitlines(keepends=True):
            if _CPP_TYPED_SIG_LINE_RE.match(line):
                sig = re.sub(r",(?=\S)", ", ", line.strip())
                out_lines.append(f"```cpp\n{sig}\n```\n")
                changed = True
            else:
                out_lines.append(line)
        return "".join(out_lines) if changed else segment

    parts: list[str] = []
    last = 0
    for match in _NON_CODE_TABLE_BLOCK_RE.finditer(md):
        if match.start() > last:
            parts.append(_fence_cpp_lines(md[last : match.start()]))
        parts.append(match.group(0))
        last = match.end()
    if last < len(md):
        parts.append(_fence_cpp_lines(md[last:]))
    return "".join(parts)


def render_content_markdown(content: AnalysisContent) -> str:
    """Return content Markdown with links and page furniture normalized.

    Figures are preserved in the original Markdown for chart evaluation.
    Page header, footer, and number comments are unwrapped in their Markdown
    spans, preserving their original text and formatting instead of substituting
    structured paragraph content. Hyperlinks
    with structured spans are replaced with their visible content; spanless
    links are preserved because they cannot be located authoritatively.
    Non-furniture paragraphs use a local regex to fold standalone multiline
    bold blocks onto one line by replacing their internal line boundaries with
    spaces. Escaped ordered-list markers in Markdown paragraphs are unescaped.
    MMI ImageUrl/Description HTML comments are stripped, non-tabular wrapper
    tables (1x1 JSON boxes, borderless numbered-clause layouts) are unwrapped,
    LaTeX inside HTML table cells is converted to plain Unicode text, prose
    chemical/unit LaTeX and \\mathrm commands are normalized, prose line-wrap
    hyphens and intra-CJK spacing artifacts are cleaned, inconsistent
    numbered/lettered ATX outline heading levels are aligned, and unmistakable
    pure-code pages or standalone typed C/C++ method declarations are fenced.
    Raw responses and layout are unchanged.
    """
    md = content.markdown or ""
    if not md:
        return md

    edits: list[tuple[int, int, str]] = []
    for paragraph in getattr(content, "paragraphs", None) or []:
        role = paragraph.role
        if paragraph.span is None:
            raise ValueError(f"CU {role} paragraph has no span")
        start = int(paragraph.span.offset)
        paragraph_markdown = md[start : start + int(paragraph.span.length)]
        edits.extend(_paragraph_markdown_edits(paragraph_markdown, role, start))

    for hyperlink in getattr(content, "hyperlinks", None) or []:
        if hyperlink.span is None:
            continue
        start = int(hyperlink.span.offset)
        stop = start + int(hyperlink.span.length)
        edits.append((start, stop, hyperlink.content or ""))

    md = _apply_markdown_edits(md, edits)
    md = _strip_mmi_html_comments(md)
    md = _unwrap_layout_tables(md)
    md = _normalize_table_latex(md)
    md = _normalize_prose_latex(md)
    md = _normalize_prose_markdown(md)
    md = _normalize_atx_heading_hierarchy(md)
    md = _fence_code_blocks(md)
    return md
