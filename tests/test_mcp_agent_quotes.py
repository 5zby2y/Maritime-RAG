"""Verbatim quote choices for citation repair; no model or database required."""
import mcp_agent
from mcp_agent import quote_choices, restore_selected_quotes


def evidence(count, text):
    return [{'id': f'S{i}', 'text': text} for i in range(1, count + 1)]


def test_quotes_are_short_verbatim_spans():
    choices = quote_choices(evidence(1, '船舶应检查锚设备。系泊缆绳应加设副缆。'))
    assert choices[0]['source'] == 'S1'
    assert choices[0]['quotes'] == ['船舶应检查锚设备。', '系泊缆绳应加设副缆。']
    assert all(len(quote) <= mcp_agent.QUOTE_CHOICE_LEN for quote in choices[0]['quotes'])


def test_long_sentences_are_split_into_consecutive_windows():
    body = '甲' * 250
    choices = quote_choices(evidence(1, body))
    quotes = choices[0]['quotes']
    assert quotes == [body[:120], body[120:240], body[240:]]
    assert ''.join(quotes) == body


def test_total_number_of_choices_is_capped():
    body = '乙' * 6000
    choices = quote_choices(evidence(25, body))
    total = sum(len(item['quotes']) for item in choices)
    assert total <= mcp_agent.QUOTE_CHOICES_TOTAL
    assert all(item['quotes'] for item in choices)


def test_single_source_keeps_the_per_source_limit():
    body = '丙' * 20000
    quotes = quote_choices(evidence(1, body))[0]['quotes']
    assert len(quotes) == mcp_agent.QUOTE_CHOICES_PER_SOURCE


def test_restore_selected_quotes_fills_in_verbatim_text():
    choices = quote_choices(evidence(1, '船舶应检查锚设备。系泊缆绳应加设副缆。'))
    data = {'claims': [{'text': '应加设副缆', 'support': [{'source': 'S1', 'quote_index': 1}]}]}
    restored = restore_selected_quotes(data, choices)
    assert restored['claims'][0]['support'][0]['quote'] == '系泊缆绳应加设副缆。'


def test_restore_selected_quotes_ignores_out_of_range_indices():
    choices = quote_choices(evidence(1, '船舶应检查锚设备。'))
    data = {'claims': [{'support': [{'source': 'S1', 'quote_index': 9},
                                    {'source': 'S9', 'quote_index': 0}]}]}
    restored = restore_selected_quotes(data, choices)
    assert 'quote' not in restored['claims'][0]['support'][0]
    assert 'quote' not in restored['claims'][0]['support'][1]


def test_restore_selected_quotes_passes_through_non_objects():
    assert restore_selected_quotes('not a dict', []) == 'not a dict'
