"""Local tool helpers that need no model, database or network."""
import pytest

from mcp.server.mcpserver.exceptions import ToolError
import tool_server


def test_speed_convert_between_all_units():
    assert tool_server.speed_convert(10)['value'] == pytest.approx(18.52)
    assert tool_server.speed_convert(10, 'km/h', 'm/s')['value'] == pytest.approx(2.7778, abs=1e-4)
    assert tool_server.speed_convert(1, 'm/s', 'knots')['value'] == pytest.approx(1.9438, abs=1e-4)


@pytest.mark.parametrize('value, from_unit, to_unit', [
    (-1, 'knots', 'km/h'),
    (float('nan'), 'knots', 'km/h'),
    (10, 'mph', 'km/h'),
    (10, 'knots', 'mph'),
])
def test_speed_convert_rejects_bad_input(value, from_unit, to_unit):
    with pytest.raises(ToolError, match='速度须为非负有限数'):
        tool_server.speed_convert(value, from_unit, to_unit)


def test_webpage_text_prefers_main_content_and_drops_noise():
    html = ('<html><head><title>上海港通告</title><style>body{}</style></head><body>'
            '<nav>导航</nav><main><p>航道封闭。</p><script>alert(1)</script></main>'
            '<footer>页脚</footer></body></html>')
    title, text = tool_server.webpage_text(html)
    assert title == '上海港通告'
    assert '航道封闭。' in text
    assert 'alert' not in text and '页脚' not in text and '导航' not in text


def test_webpage_text_falls_back_to_the_whole_document():
    title, text = tool_server.webpage_text('<html><body><p>正文</p></body></html>')
    assert title == ''
    assert '正文' in text


@pytest.mark.parametrize('url', [
    'ftp://example.com/page',
    'file:///C:/secret.pdf',
    'https://user:password@example.com/',
    'http://127.0.0.1:8000/',
    'http://localhost/admin',
])
def test_public_url_rejects_non_public_addresses(url):
    with pytest.raises(ValueError):
        tool_server.public_url(url)
