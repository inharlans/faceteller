import {describe, expect, it} from 'vitest';
import {renderToStaticMarkup} from 'react-dom/server';
import {DETAIL_DEFAULTS, DetailView, scaleOf, type DetailVariant} from '../src/DetailView';
import type {ReportJudgement, ResearchReport} from '../src/types';

// Synthetic report; no real person's result.
const measured = (name: string, region: string, value: number, cuts: number[], cls: string, status = '확정', confidence = .8): ReportJudgement => ({name, region, method: cuts.length === 1 ? 'VGGT 맞춤식' : '정면 수치', value, class: cls, confidence, threshold: .6, status,
  measure: {label: '합성 측정', value, unit: '비율', cuts, cut_classes: cuts.length === 1 ? ['보통', '높음'] : ['짧음', '보통', '김']}});
const cnn = (name: string, region: string, cls: string): ReportJudgement => ({name, region, method: 'CNN', value: null, class: cls, confidence: .7, threshold: .6, status: '확정', probabilities: {일자: .3, 곡선: .7}});
const passage = (id: string, requirement: string[], regions: string[], valence = '좋음') => ({representative: id, requirement, valence, G: .9, regions, features: Object.fromEntries(requirement.map(r => [r.split(' ')[0], {class: r.split(':')[1], confidence: .8, held: false}])),
  translation: `합성 번역 ${id}.`, original_text: `合成${id}。`, source: '합성서', source_detail: {title_ko: '합성서', section: '合成', url: 'https://example.org/x'}});
const report = {schema: 'faceteller-research-report-v1', judgements: {F09: measured('코 길이', '코', .366, [.355, .377], '보통'), F15: measured('인중 길이', '인중', .12, [.111, .127], '보통', '보류', .5), F20: measured('광대 돌출', '광대', 1.8, [-.3], '높음'), F05: cnn('눈썹 휨', '눈썹', '곡선')},
  plan_C_selected: [passage('S-1', ['F05 눈썹 휨:곡선'], ['눈썹'])], all_matching: [passage('S-1', ['F05 눈썹 휨:곡선'], ['눈썹']), passage('S-2', ['F09 코 길이:보통', 'F05 눈썹 휨:곡선'], ['코', '눈썹'], '나쁨')],
  blocked_by_hold: [], held_judgements: [], cnn_check: {}, callouts: [{region: '눈썹', tone: '좋음', text: '합성 부위 문구입니다.'}]} as unknown as ResearchReport;

describe('details under the report sheet', () => {
  it('places a value between two cuts on a straight scale and names its zone', () => {
    const s = scaleOf(report.judgements.F09)!;
    expect(s.zones.map(z => [z.label, z.on])).toEqual([['짧음', false], ['보통', true], ['김', false]]);
    expect(s.at).toBeCloseTo((.366 - (.355 - 1.25 * .022)) / (3.5 * .022), 6);
    expect(scaleOf(measured('합성', '코', 9, [.355, .377], '김'))!.at).toBe(.97);            // far outside: kept on the track
  });
  it('places a value with one cut on its side, as far out as the confidence says', () => {
    const s = scaleOf(report.judgements.F20)!;
    expect(s.zones.map(z => z.on)).toEqual([false, true]); expect(s.at).toBeCloseTo(.5 + .3 * .9, 6);
    expect(scaleOf(report.judgements.F05)).toBeNull();                                        // a classifier feature has no scale
  });
  it('draws every layout with the measured values, the held judgement and the records', () => {
    for (const variant of ['regions', 'board', 'story'] as DetailVariant[]) {
      const html = renderToStaticMarkup(<DetailView report={report} variant={variant}/>);
      for (const text of ['코 길이', '0.366', '경계 0.355, 0.377', '판정 보류', '합성 번역 S-1.', '合成S-1。', '결과지 1번', '눈썹 곡선 · 코 길이 보통'.replace('눈썹 곡선 · 코 길이 보통', '코 길이 보통 · 눈썹 곡선'), '원문 보기']) expect(html, `${variant}: ${text}`).toContain(text);
    }
    const tabs = renderToStaticMarkup(<DetailView report={report} variant="tabs"/>);
    expect(tabs).toContain('role="tablist"'); expect(tabs).toContain('내 측정값 3'); expect(tabs).toContain('보류 1');
  });
  it('follows the switches: no figures, no classical text, only the records on the sheet', () => {
    const html = renderToStaticMarkup(<DetailView report={report} variant="regions" options={{...DETAIL_DEFAULTS, numbers: false, original: false, all: false, confidence: false}}/>);
    expect(html).not.toContain('측정값 <b>'); expect(html).not.toContain('合成S-1。'); expect(html).not.toContain('합성 번역 S-2.'); expect(html).not.toContain('신뢰도 0.80');
    expect(html).toContain('합성 번역 S-1.'); expect(html).toContain('합성 부위 문구입니다.');
  });
});
