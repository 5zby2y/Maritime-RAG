"""Pure tests for Hybrid Retrieval ranking and comparison routing."""
from retrieval_fusion import prepare_lexical_query, rrf_fuse
from rag_retrieval import is_comparison_question


def row(chunk_id, *, dense=None, lexical=None):
    return {'chunk_id': chunk_id, 'score': dense, 'lexical_score': lexical}


def test_rrf_rewards_chunks_supported_by_both_channels():
    dense = [row('A', dense=.90), row('B', dense=.80), row('C', dense=.70)]
    lexical = [row('B', lexical=.60), row('A', lexical=.50), row('D', lexical=.40)]
    fused = rrf_fuse(dense, lexical, top_k=4)
    assert {item['chunk_id'] for item in fused[:2]} == {'A', 'B'}
    assert all(0 < item['fusion_score'] <= 1 for item in fused)
    assert fused[0]['retrieval_method'] == 'hybrid'


def test_rrf_can_disable_one_channel_with_weight_zero():
    dense = [row('A', dense=.90), row('B', dense=.80)]
    lexical = [row('B', lexical=.99), row('C', lexical=.80)]
    fused = rrf_fuse(dense, lexical, top_k=2, lexical_weight=0)
    assert [item['chunk_id'] for item in fused] == ['A', 'B']


def test_comparison_router_recognizes_natural_chinese_difference_questions():
    assert is_comparison_question('比较论文A和论文B')
    assert is_comparison_question('论文A和论文B有什么区别？')
    assert is_comparison_question('A与B的主要差异是什么？')
    assert is_comparison_question('A vs B')
    assert not is_comparison_question('GeoTrackNet是什么？')


def test_lexical_query_keeps_high_signal_identifiers_in_mixed_questions():
    assert prepare_lexical_query('GeoTrackNet使用了什么模型？') == 'GeoTrackNet'
    prepared = prepare_lexical_query('MSC.1/Circ.1609 和 SOLAS V/19 有什么区别？')
    assert 'MSC.1/Circ.1609' in prepared and 'SOLAS' in prepared
    assert ' OR ' in prepared


def test_lexical_query_keeps_pure_chinese_as_fallback():
    query = '船舶防台风有哪些准备要求'
    assert prepare_lexical_query(query) == query
