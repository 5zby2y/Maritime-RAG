"""Citation and verbatim-quote validation; no model or database required."""
import pytest

from answer_generator import normalized_quote, validate_answer

EVIDENCE = [{'id': 'S1', 'text': '船舶应在台风来临前检查锚设备。系泊缆绳应加设副缆。'},
            {'id': 'S2', 'text': '能见度不良时应鸣放雾号。'}]


def answered(claims, limitations=''):
    return {'status': 'answered', 'claims': claims, 'limitations': limitations}


def claim(text, citations, quotes):
    return {'text': text, 'citations': citations,
            'support': [{'source': sid, 'quote': quote} for sid, quote in zip(citations, quotes)]}


def test_normalized_quote_ignores_whitespace_and_break_tags():
    assert normalized_quote('检查 锚设备<br/>与副缆') == '检查锚设备与副缆'


def test_valid_answer_returns_used_source_ids():
    data = answered([claim('应检查锚设备。', ['S1'], ['船舶应在台风来临前检查锚设备。'])])
    result, ids = validate_answer(data, EVIDENCE)
    assert ids == ['S1']
    assert result['status'] == 'answered'


def test_partial_answer_survives_with_limitations():
    data = {'status': 'partial', 'claims': [claim('应检查锚设备。', ['S1'], ['船舶应在台风来临前检查锚设备。'])],
            'limitations': '未说明副缆规格。'}
    _, ids = validate_answer(data, EVIDENCE)
    assert ids == ['S1']


@pytest.mark.parametrize('data, reason', [
    ({'status': 'answered', 'claims': [], 'limitations': ''}, '缺少有引用的事实'),
    ({'status': 'partial', 'claims': [claim('应检查锚设备。', ['S1'], ['船舶应在台风来临前检查锚设备。'])],
      'limitations': ''}, '部分回答必须说明不足'),
    ({'status': 'insufficient',
      'claims': [claim('应检查锚设备。', ['S1'], ['船舶应在台风来临前检查锚设备。'])],
      'limitations': '缺证据。'}, '证据不足回答必须说明不足且不得附带事实结论'),
    ({'status': 'insufficient', 'claims': [], 'limitations': '   '}, '证据不足回答必须说明不足'),
    (answered([claim('应检查锚设备。', ['S9'], ['船舶应在台风来临前检查锚设备。'])]), '引用了本次检索不存在的证据'),
    (answered([claim('应检查锚设备 [S1]。', ['S1'], ['船舶应在台风来临前检查锚设备。'])]), '事实文本不得自行插入引用编号'),
    (answered([claim('应检查锚设备。', ['S1'], ['船舶应检查锚设备。'])]), '支持片段并非连续证据原文'),
    (answered([claim('应检查锚设备。', ['S1'], ['能见度不良时应鸣放雾号。'])]), '支持片段并非连续证据原文'),
    (answered([claim('应检查锚设备。', ['S1', 'S2'],
                     ['船舶应在台风来临前检查锚设备。', '船舶应在台风来临前检查锚设备。'])]), '支持片段并非连续证据原文'),
    ({'status': 'answered',
      'claims': [claim('应检查锚设备。', ['S1'], ['船舶应在台风来临前检查锚设备。'])],
      'limitations': '见 [S1] 的说明。'}, '不足说明不得自行插入引用编号'),
    ({'status': 'other', 'claims': [], 'limitations': ''}, '回答结构不符合约定'),
])
def test_invalid_answers_are_rejected(data, reason):
    with pytest.raises(ValueError, match=reason):
        validate_answer(data, EVIDENCE)


def test_quote_may_span_line_breaks_but_not_be_rewritten():
    data = answered([claim('应加设副缆。', ['S1'], ['系泊缆绳\n应加设副缆。'])])
    _, ids = validate_answer(data, EVIDENCE)
    assert ids == ['S1']
