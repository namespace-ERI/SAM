import unittest
from unittest.mock import patch

from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
from gizmo_runtime.tools.search_tool import SearchTool
from gizmo_runtime.tools.visit_tool import VisitTool


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


class OnlineToolTransportTests(unittest.TestCase):
    @patch("gizmo_runtime.tools.search_tool.requests.post")
    def test_search_uses_serper_endpoint_and_headers(self, mock_post):
        mock_post.return_value = _FakeResponse(
            200,
            {"organic": [{"title": "Example", "link": "https://example.com"}]},
        )
        tool = SearchTool(api_key="serper-key", max_workers=1)

        result = tool.execute(["example domain"])

        self.assertIn("Example", result)
        _, kwargs = mock_post.call_args
        self.assertEqual(mock_post.call_args.args[0], "https://google.serper.dev/search")
        self.assertEqual(kwargs["headers"]["X-API-KEY"], "serper-key")
        self.assertEqual(kwargs["json"]["q"], "example domain")
        self.assertNotIn("token", kwargs["json"])

    @patch("gizmo_runtime.tools.google_scholar_tool.requests.post")
    def test_scholar_uses_serper_scholar_endpoint_and_headers(self, mock_post):
        mock_post.return_value = _FakeResponse(
            200,
            {"organic": [{"title": "Paper", "link": "https://example.com/paper"}]},
        )
        tool = GoogleScholarTool(api_key="serper-key", max_workers=1)

        result = tool.execute(["paper"])

        self.assertIn("Paper", result)
        _, kwargs = mock_post.call_args
        self.assertEqual(mock_post.call_args.args[0], "https://google.serper.dev/scholar")
        self.assertEqual(kwargs["headers"]["X-API-KEY"], "serper-key")
        self.assertEqual(kwargs["json"]["q"], "paper")
        self.assertNotIn("token", kwargs["json"])

    @patch("gizmo_runtime.tools.visit_tool.requests.get")
    def test_visit_uses_jina_reader_get(self, mock_get):
        mock_get.return_value = _FakeResponse(
            200,
            text="# Example Domain\n\nThis domain is for examples.",
        )
        tool = VisitTool(
            jina_api_key="jina-key",
            llm_api_key="unused",
            llm_base_url="http://localhost:1/v1",
            llm_model="unused",
            jina_base_url="https://r.jina.ai/",
        )

        content = tool._fetch_jina("https://example.com")

        self.assertIn("Example Domain", content)
        _, kwargs = mock_get.call_args
        self.assertEqual(mock_get.call_args.args[0], "https://r.jina.ai/https://example.com")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer jina-key")
        self.assertEqual(kwargs["headers"]["X-Return-Format"], "markdown")


if __name__ == "__main__":
    unittest.main()
