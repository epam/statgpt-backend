import pytest
from pydantic import ValidationError

from statgpt.app.chains.sdmx_query_app import SdmxQueryAppArgs
from statgpt.common.schemas.tool_details import SdmxQueryAppDetails


def _args(**kwargs) -> SdmxQueryAppArgs:
    return SdmxQueryAppArgs(inputs={}, **kwargs)


class TestPathValidation:
    """`SdmxQueryAppArgs.path` validation is the SSRF guard: the trusted base URL is
    prepended verbatim (no urljoin), so the only defense is rejecting any caller path
    that could escape the configured host or base path."""

    def test_simple_path_is_accepted(self):
        args = _args(path="/structure/dataflow/IMF.RES/ED/1.0.0")
        assert args.path == "/structure/dataflow/IMF.RES/ED/1.0.0"

    @pytest.mark.parametrize(
        "path",
        [
            "foo",
            "structure/dataflow",
            "https://malicious.com",
            "http://malicious.com/path",
            "malicious.com/path",
            "?query=only",
            "",
        ],
    )
    def test_path_without_leading_slash_is_rejected(self, path: str):
        with pytest.raises(ValidationError, match="must start with '/'"):
            _args(path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "//malicious.com",
            "//malicious.com/path",
            "///malicious.com",
            "/path/with/://embedded",
            "/redirect?next=https://malicious.com",
        ],
    )
    def test_protocol_relative_and_scheme_paths_are_rejected(self, path: str):
        with pytest.raises(ValidationError, match="domain-less"):
            _args(path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "/..",
            "/../config",
            "/../../config",
            "/a/../b",
            "/./config",
            "/data/..",
            "/..?details=full",
            "/%2e%2e/%2E%2E/config",
            "/.%2e/config",
            "/%252e%252e/config",  # double-encoded
            "/path%2F..%2Fother",
            "/..%2fconfig",
            "/..\\..\\config",
            "/..;/..;/config",
        ],
    )
    def test_dot_segments_are_rejected(self, path: str):
        with pytest.raises(ValidationError, match="'.' or '..' segments"):
            _args(path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "/%25252e%25252e/x",  # triple-encoded
            "/%" + "25" * 100_000 + "2e",  # rejected after a few passes, not decoded level by level
        ],
    )
    def test_over_encoded_paths_are_rejected(self, path: str):
        with pytest.raises(ValidationError, match="percent-encoded more than twice"):
            _args(path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "/config",
            "/config/",
            "/config?x=1",
            "/api/v0/config",
            "/CONFIG",
            "/%63onfig",
            "/%2563onfig",  # double-encoded
            "/config;x=1",
            "/api%2Fconfig",
            "/api\\config",
        ],
    )
    def test_config_endpoint_is_rejected(self, path: str):
        with pytest.raises(ValidationError, match="configuration endpoint"):
            _args(path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "/@malicious.com",
            "/structure/dataflow/IMF.RES/ED/1.0.0?details=full",
            "/data?startPeriod=2020&endPeriod=2024",
            "/a?next=//malicious.com",  # '//' only forbidden as a path prefix, not in a query string
            "/data/A..B/C...D",  # dots inside a segment are not traversal
            "/data?filter=../x",  # query strings are not path-resolved
            "/structure/dataflow/A/configuration/1.0",  # only the exact `config` segment is blocked
            "/data?config=1",
        ],
    )
    def test_tricky_but_on_host_paths_are_allowed(self, path: str):
        args = _args(path=path)
        assert args.path == path


class TestBodyValidation:
    """`body` is only meaningful for `POST`; supplying it with `GET` is rejected
    instead of being silently ignored."""

    def test_body_with_get_is_rejected(self):
        with pytest.raises(ValidationError, match="not supported for `GET`"):
            _args(path="/data", method="GET", body={"key": "value"})

    def test_body_with_post_is_accepted(self):
        args = _args(path="/availability", method="POST", body={"key": "value"})
        assert args.body == {"key": "value"}


class TestBaseUrlTrailingSlash:
    """`get_base_url` trims trailing slashes so concatenation with a leading-'/' path
    never yields a double slash."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("https://sdmx.example.org/api", "https://sdmx.example.org/api"),
            ("https://sdmx.example.org/api/", "https://sdmx.example.org/api"),
            ("https://sdmx.example.org/api///", "https://sdmx.example.org/api"),
        ],
    )
    def test_trailing_slashes_are_trimmed(self, raw: str, expected: str):
        details = SdmxQueryAppDetails(base_url_raw=raw)
        assert details.get_base_url() == expected
