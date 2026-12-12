from src.introspect.full_run import sample_spans, sample_areas
from src.introspect.pipeline import ContentSpan


def test_uniform_sampling_covers_first_last_and_disjoint_content_spans():
    spans=(ContentSpan(3,10,0,'system','system'),ContentSpan(12,20,0,'system','system'))
    actual=[s.start for s in sample_spans(spans,8,'uniform')]
    assert actual==[3,5,7,9,13,15,17,19]
    assert not ({10,11}&set(actual))


def test_each_area_gets_uniform_coverage_and_assistant_end_is_included():
    spans=(ContentSpan(3,1341,0,'system','system'),ContentSpan(1350,1390,1,'assistant','cot'),
           ContentSpan(1390,1450,1,'assistant','assistant'),ContentSpan(1450,1451,1,'assistant','assistant-end'))
    actual=sample_areas(spans,8)
    assert len(actual)==24
    assert [s.start for s in actual[:8]]==[3,194,385,576,767,958,1149,1340]
    assert actual[8].start==1350 and actual[15].start==1389
    assert actual[16].start==1390 and actual[-1].start==1450
