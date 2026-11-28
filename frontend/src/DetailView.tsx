import {useState, type ReactNode} from 'react';
import {pickCallouts, sheetTitle, sourceText} from './FaceReport';
import {leftOutReason, scanText, withUnit} from './ResearchReport';
import {NOTICE, type ReportJudgement, type ReportPassage, type ResearchReport} from './types';
import './detail.css';

// The details under the report sheet, for the person whose face it is (2026-11-28). Four layouts of the same content:
// by face part (the one the app shows, chosen 2026-11-28), a summary board, a guided reading, compact tabs. Everything
// shown comes from the report; nothing is computed anew except where a mark sits on its scale.
export type DetailVariant = 'regions' | 'board' | 'story' | 'tabs';
/** numbers: measured values, cuts and probabilities in figures. confidence: the confidence beside a judgement.
 *  original: the classical text. all: every matching passage, not only the ones on the sheet. */
export interface DetailOptions {numbers: boolean; confidence: boolean; original: boolean; all: boolean}
export const DETAIL_DEFAULTS: DetailOptions = {numbers: true, confidence: true, original: true, all: true};

const REGIONS: [string, string][] = [['눈썹', '눈썹'], ['눈', '눈'], ['미간', '미간'], ['코', '코'], ['광대', '광대'], ['인중', '인중'], ['입', '입'], ['얼굴형', '턱']];
const VALENCE: Record<string, string> = {좋음: 'favorable', 나쁨: 'unfavorable', 섞임: 'mixed', 중립: 'neutral'};
const two = (n: number | null | undefined) => typeof n === 'number' && Number.isFinite(n) ? n.toFixed(2) : '–';
const method = (m: string | null) => m === 'CNN' ? '사진 판독' : m?.startsWith('VGGT') ? '3차원 측정' : '거리·각도 측정';
const httpsUrl = (u?: string | null) => u && /^https:\/\//.test(u) ? u : null;

interface Feature {key: string; j: ReportJudgement; state: 'confirmed' | 'held' | 'none'}
interface Model {features: Feature[]; passages: {p: ReportPassage; rank: number; note: string}[]; blocked: ReportPassage[]; sentences: Record<string, {tone: string; text: string}>; counts: {features: number; confirmed: number; held: number; matching: number; selected: number}}
function build(report: ResearchReport, o: DetailOptions): Model {
  const features = Object.keys(report.judgements).sort().map(key => {const j = report.judgements[key]; return {key, j, state: j.status === '확정' ? 'confirmed' as const : j.status === '보류' ? 'held' as const : 'none' as const};});
  const chosen = report.plan_C_selected, ids = chosen.map(p => p.representative);
  const rest = report.all_matching.filter(p => !ids.includes(p.representative));
  return {features, blocked: report.blocked_by_hold, sentences: Object.fromEntries(pickCallouts(report).map(c => [c.region, {tone: c.tone, text: c.text}])),
    passages: [...chosen.map((p, i) => ({p, rank: i + 1, note: ''})), ...(o.all ? rest.map(p => ({p, rank: 0, note: leftOutReason(p, chosen)})) : [])],
    counts: {features: features.length, confirmed: features.filter(f => f.state === 'confirmed').length, held: features.filter(f => f.state === 'held').length, matching: report.all_matching.length, selected: chosen.length}};
}

/** Where a measured value sits between its cuts. Two cuts: a straight scale of the value, a little wider than the
 *  cuts. One cut: the side the value is on, as far from the cut as the confidence says (0.5 at the cut, 1 at the end). */
export function scaleOf(j: ReportJudgement): {zones: {label: string; share: number; on: boolean}[]; at: number} | null {
  const m = j.measure;
  if (!m || typeof m.value !== 'number' || !m.cuts?.length || !m.cut_classes) return null;
  const k = m.cut_classes, clamp = (v: number) => Math.max(.03, Math.min(.97, v));
  if (m.cuts.length === 2 && k.length === 3) {
    const [a, b] = m.cuts, d = b - a || 1, lo = a - 1.25 * d, on = m.value < a ? 0 : m.value >= b ? 2 : 1;
    return {zones: k.map((label, i) => ({label, share: i === 1 ? 1 : 1.25, on: i === on})), at: clamp((m.value - lo) / (3.5 * d))};
  }
  if (m.cuts.length === 1 && k.length === 2) {
    const up = m.value >= m.cuts[0], far = Math.max(0, Math.min(.5, (j.confidence ?? .5) - .5));
    return {zones: k.map((label, i) => ({label, share: 1, on: (i === 1) === up})), at: clamp(.5 + (up ? 1 : -1) * far * .9)};
  }
  return null;
}

function Verdict({f, o}: {f: Feature; o: DetailOptions}) {
  const j = f.j;
  if (f.state === 'none') return <span className="dv-verdict none">{j.status}</span>;
  return <><span className={`dv-verdict ${f.state}`}>{f.state === 'held' ? <><i aria-hidden="true">Ⅱ</i>판정 보류</> : j.class}</span>
    {f.state === 'held' && <span className="dv-aside">{j.class}에 가깝지만 경계 근처</span>}{o.confidence && j.confidence !== null && <span className="dv-conf">신뢰도 {two(j.confidence)}</span>}</>;
}
/** The mark of one feature: the value on its scale, or the classifier's probabilities as one bar in parts. */
function Mark({f, o, labels = true}: {f: Feature; o: DetailOptions; labels?: boolean}) {
  const j = f.j, s = scaleOf(j), m = j.measure, pr = j.probabilities ? Object.entries(j.probabilities) : null;
  if (s && m) {
    const text = `${withUnit(m.value, m.unit)} · 경계 ${m.cuts!.map(c => withUnit(c, m.unit)).join(', ')}`;
    return <div className={`dv-mark ${f.state}`}><div className="dv-scale" role="img" tabIndex={0} aria-label={`${j.name} ${text}, ${j.class ?? ''} 구간`} data-tip={text}>
      <div className="dv-track">{s.zones.map(z => <i key={z.label} className={z.on ? 'on' : ''} style={{flexGrow: z.share}}/>)}<b style={{left: `${s.at * 100}%`}}/></div>
      {labels && <div className="dv-zones" aria-hidden="true">{s.zones.map(z => <span key={z.label} className={z.on ? 'on' : ''} style={{flexGrow: z.share}}>{z.label}</span>)}</div>}</div>
      {o.numbers && labels && <p className="dv-fig">측정값 <b>{withUnit(m.value, m.unit)}</b> · 경계 {m.cuts!.map(c => withUnit(c, m.unit)).join(', ')}</p>}</div>;
  }
  if (pr?.length) {
    const text = pr.map(([c, v]) => `${c} ${two(v)}`).join(', ');
    return <div className={`dv-mark ${f.state}`}><div className="dv-scale" role="img" tabIndex={0} aria-label={`${j.name} 분류 확률 ${text}`} data-tip={text}>
      <div className="dv-track parts">{pr.map(([c, v]) => <i key={c} className={c === j.class ? 'on' : ''} style={{flexGrow: Math.max(v, .02)}}/>)}</div>
      {labels && <div className="dv-zones" aria-hidden="true">{pr.map(([c, v]) => <span key={c} className={c === j.class ? 'on' : ''} style={{flexGrow: Math.max(v, .02)}}>{v >= .14 ? c : ''}</span>)}</div>}</div>
      {o.numbers && labels && <p className="dv-fig">확률 {pr.map(([c, v], i) => <span key={c}>{i ? ' · ' : ''}{c === j.class ? <b>{c} {two(v)}</b> : `${c} ${two(v)}`}</span>)}</p>}</div>;
  }
  return null;
}
const how = (j: ReportJudgement) => j.measure ? j.measure.label : j.method === 'CNN' ? '사진에서 이 부위를 잘라 신경망 다섯 개가 판독한 확률의 평균입니다.' : '';
function FeatureRow({f, o, explain}: {f: Feature; o: DetailOptions; explain?: boolean}) {
  return <div className={`dv-feat ${f.state}`}><p className="dv-feat-head"><b>{f.j.name}</b><Verdict f={f} o={o}/></p><Mark f={f} o={o}/>
    {explain && how(f.j) && <p className="dv-how"><span>{method(f.j.method)}</span>{how(f.j)}</p>}</div>;
}

function Passage({p, rank, note, o, features, quote}: {p: ReportPassage; rank: number; note: string; o: DetailOptions; features: Record<string, ReportJudgement>; quote?: boolean}) {
  const url = httpsUrl(p.source_detail?.url), scan = scanText(p.source_detail?.scan_page, p.source_detail?.scan_page_end);
  const others = (p.lines || []).flatMap(l => l.entries).filter(e => e.id !== p.representative), draft = /unreviewed|ai/i.test(`${p.annotation_status || ''} ${p.translation_kind || ''}`);
  return <article className={`dv-pass${quote ? ' quote' : ''}`} data-valence={VALENCE[p.valence] || 'neutral'}>
    <header><span className="dv-seal">{p.valence}</span><b>{sheetTitle(p.requirement)}</b>{rank > 0 ? <span className="dv-badge">결과지 {rank}번</span> : note && <span className="dv-badge quiet">{note}</span>}</header>
    {quote && o.original && p.original_text && <p className="dv-orig" lang="zh">{p.original_text}</p>}
    <p className="dv-trans">{p.translation || '번역 없음'}</p>
    {!quote && o.original && p.original_text && <p className="dv-orig" lang="zh">{p.original_text}</p>}
    <p className="dv-src"><b>출처</b>{sourceText(p)}{scan && <span> · {scan}</span>}{url && <> · <a href={url} target="_blank" rel="noopener noreferrer">원문 보기</a></>}</p>
    <ul className="dv-why" aria-label="이 기록이 해당한 이유">{Object.keys(p.features).map(k => {const j = features[k]; return j ? <li key={k}>{j.name} <b>{p.features[k].class}</b>{o.numbers && j.measure && typeof j.measure.value === 'number' ? ` ${withUnit(j.measure.value, j.measure.unit)}` : ''}</li> : null;})}</ul>
    {others.length > 0 && <details className="dv-more"><summary>같은 생김새를 다룬 다른 기록 {others.length}건</summary><ul>{others.map(e => <li key={e.id}><p>{e.translation || '번역 없음'} <span className="dv-book">{e.source || e.source_detail?.title_ko || ''}</span></p>
      {o.original && e.original_text && <p className="dv-orig" lang="zh">{e.original_text}</p>}</li>)}</ul></details>}
    {draft && <p className="dv-fine">번역은 자동으로 만든 초안이며 사람이 검수하기 전입니다.</p>}
  </article>;
}

function Held({m, o}: {m: Model; o: DetailOptions}) {
  const held = m.features.filter(f => f.state !== 'confirmed');
  if (!held.length) return <p className="dv-empty">판정을 미룬 특징이 없습니다.</p>;
  return <div className="dv-held">{held.map(f => <div key={f.key} className="dv-feat held"><p className="dv-feat-head"><b>{f.j.name}</b><Verdict f={f} o={o}/></p><Mark f={f} o={o}/>
    <p className="dv-how">{f.state === 'held' ? `신뢰도가 기준 ${two(f.j.threshold)}에 못 미쳐 확정하지 않았습니다. 이 특징을 조건으로 하는 기록은 고르지 않았습니다.` : '이 사진에서는 잴 수 없었습니다.'}</p></div>)}</div>;
}
function Notes({report, notice}: {report: ResearchReport; notice?: string}) {
  const licenses = [...new Set(report.all_matching.map(p => p.source_detail?.license).filter((v): v is string => !!v))];
  return <ul className="dv-notes"><li>{notice || NOTICE}</li><li>신뢰도는 판정이 경계에서 얼마나 떨어져 있는지를 나타내는 값이며 정답일 확률이 아닙니다.</li>
    <li>기준(0.6)에 못 미치는 판정은 보류하고, 그 특징을 조건으로 하는 기록은 고르지 않습니다.</li>{licenses.length > 0 && <li>문헌 원문의 이용 조건: {licenses.join(' / ')}</li>}</ul>;
}
/** Every feature in one table: the table view of the marks above. */
function FeatureTable({m, o, marks}: {m: Model; o: DetailOptions; marks?: boolean}) {
  return <div className="dv-scroll"><table className="dv-table"><thead><tr><th>부위</th><th>특징</th><th>결과</th>{marks && <th>어디쯤인지</th>}<th>측정값</th>{o.confidence && <th>신뢰도</th>}<th>잰 방법</th></tr></thead>
    <tbody>{m.features.map(f => {const j = f.j, pr = j.probabilities && j.class ? j.probabilities[j.class] : null;
      return <tr key={f.key} className={f.state}><td>{REGIONS.find(r => r[0] === j.region)?.[1] ?? j.region}</td><th scope="row">{j.name}</th>
        <td>{f.state === 'held' ? <span className="dv-verdict held"><i aria-hidden="true">Ⅱ</i>보류</span> : f.state === 'none' ? j.status : j.class}</td>{marks && <td className="dv-cell-mark"><Mark f={f} o={o} labels={false}/></td>}
        <td className="num">{j.measure && typeof j.measure.value === 'number' ? withUnit(j.measure.value, j.measure.unit) : typeof pr === 'number' ? `확률 ${two(pr)}` : '–'}</td>{o.confidence && <td className="num">{two(j.confidence)}</td>}<td>{method(j.method)}</td></tr>;})}</tbody></table></div>;
}
const Section = ({title, sub, children}: {title: string; sub?: string; children: ReactNode}) => <section className="dv-section"><h3>{title}{sub && <small>{sub}</small>}</h3>{children}</section>;

/** By face part: what was measured for each part, the sheet's sentence for it, and the records about it. */
function Regions({report, m, o}: {report: ResearchReport; m: Model; o: DetailOptions}) {
  const single = (r: string) => m.passages.filter(x => x.p.regions.length === 1 && x.p.regions[0] === r), across = m.passages.filter(x => x.p.regions.length !== 1);
  return <>{REGIONS.map(([key, label]) => {const fs = m.features.filter(f => f.j.region === key), ps = single(key), s = m.sentences[key]; if (!fs.length) return null;
    return <section key={key} className="dv-region"><header><h3>{label}</h3><span>특징 {fs.length}개{fs.some(f => f.state !== 'confirmed') ? ` · 보류 ${fs.filter(f => f.state !== 'confirmed').length}개` : ''}{ps.length ? ` · 옛 기록 ${ps.length}건` : ''}</span></header>
      {s && <p className="dv-sentence">{s.text}</p>}
      <div className="dv-feats">{fs.map(f => <FeatureRow key={f.key} f={f} o={o} explain/>)}</div>
      {ps.length > 0 && <div className="dv-passes">{ps.map(x => <Passage key={x.p.representative} {...x} o={o} features={report.judgements}/>)}</div>}</section>;})}
    {across.length > 0 && <Section title="여러 부위를 함께 본 기록" sub={`${across.length}건`}><div className="dv-passes">{across.map(x => <Passage key={x.p.representative} {...x} o={o} features={report.judgements}/>)}</div></Section>}</>;
}
/** A summary board: the counts, every feature in one table with its mark, then the records. */
function Board({report, m, o}: {report: ResearchReport; m: Model; o: DetailOptions}) {
  const c = m.counts, tiles: [string, number][] = [['살펴본 특징', c.features], ['확정한 판정', c.confirmed], ['보류한 판정', c.held], ['조건이 맞는 옛 기록', c.matching], ['결과지에 실은 기록', c.selected]];
  return <><dl className="dv-tiles">{tiles.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    <Section title="특징별 측정 결과" sub="막대 위에 마우스를 올리면 값이 보입니다"><FeatureTable m={m} o={o} marks/></Section>
    <Section title="옛 기록" sub={`${m.passages.length}건`}><div className="dv-passes two">{m.passages.map(x => <Passage key={x.p.representative} {...x} o={o} features={report.judgements}/>)}</div></Section></>;
}
/** A guided reading: how it was measured, what was judged, what the books say, what was left open. */
function Story({report, m, o}: {report: ResearchReport; m: Model; o: DetailOptions}) {
  const groups: [string, string, Feature[]][] = [['사진 판독', '사진에서 부위를 잘라 신경망 다섯 개가 판독한 평균입니다.', m.features.filter(f => f.j.method === 'CNN')],
    ['거리·각도 측정', '얼굴 점 사이의 거리와 각도를 재서 정해 둔 경계값과 비교합니다.', m.features.filter(f => f.j.method !== 'CNN' && !f.j.method?.startsWith('VGGT'))],
    ['3차원 측정', '사진 세 장으로 얼굴을 3차원으로 복원해 튀어나온 정도를 잽니다.', m.features.filter(f => f.j.method?.startsWith('VGGT'))]];
  const c = m.counts;
  return <ol className="dv-steps">
    <li><h3>사진에서 이렇게 쟀습니다</h3><p className="dv-lead">특징 {c.features}개를 세 가지 방법으로 살폈습니다.</p>
      <div className="dv-methods">{groups.filter(g => g[2].length).map(([name, text, fs]) => <div key={name}><b>{name}<small>{fs.length}개</small></b><p>{text}</p><p className="dv-chips">{fs.map(f => <span key={f.key}>{f.j.name}</span>)}</p></div>)}</div></li>
    <li><h3>이런 형태로 판정했습니다</h3><p className="dv-lead">{c.confirmed}개는 확정했고{c.held ? `, ${c.held}개는 경계에 가까워 판정을 미뤘습니다.` : '.'}</p>
      <div className="dv-feats grid">{m.features.filter(f => f.state === 'confirmed').map(f => <FeatureRow key={f.key} f={f} o={o}/>)}</div></li>
    <li><h3>옛 책에는 이렇게 적혀 있습니다</h3><p className="dv-lead">확정한 형태에 맞는 기록 {c.matching}건 가운데 {c.selected}건을 결과지에 실었습니다.</p>
      <div className="dv-passes">{m.passages.map(x => <Passage key={x.p.representative} {...x} o={o} features={report.judgements} quote/>)}</div></li>
    <li><h3>판정을 미룬 항목</h3><Held m={m} o={o}/>
      {m.blocked.length > 0 && <p className="dv-lead">보류 때문에 고르지 않은 기록이 {m.blocked.length}건 있습니다: {m.blocked.map(p => sheetTitle(p.requirement)).join(', ')}</p>}</li>
  </ol>;
}
/** Compact tabs: measurements, records, what was left open. */
function Tabs({report, m, o}: {report: ResearchReport; m: Model; o: DetailOptions}) {
  const [tab, setTab] = useState(0), names = [`내 측정값 ${m.counts.confirmed}`, `옛 기록 ${m.passages.length}`, `보류 ${m.features.length - m.counts.confirmed}`];
  return <><div className="dv-tabs" role="tablist" aria-label="상세 정보">{names.map((n, i) => <button key={n} type="button" role="tab" id={`dv-tab-${i}`} aria-selected={tab === i} aria-controls="dv-tabpanel" tabIndex={tab === i ? 0 : -1} onClick={() => setTab(i)}
    onKeyDown={e => {if (e.key === 'ArrowRight') setTab((i + 1) % 3); if (e.key === 'ArrowLeft') setTab((i + 2) % 3);}}>{n}</button>)}</div>
    <div className="dv-tabpanel" id="dv-tabpanel" role="tabpanel" aria-labelledby={`dv-tab-${tab}`}>
      {tab === 0 && REGIONS.map(([key, label]) => {const fs = m.features.filter(f => f.j.region === key && f.state === 'confirmed'); return fs.length ? <div key={key} className="dv-rowgroup"><h3>{label}</h3><div className="dv-feats">{fs.map(f => <FeatureRow key={f.key} f={f} o={o}/>)}</div></div> : null;})}
      {tab === 1 && <div className="dv-passes">{m.passages.map(x => <Passage key={x.p.representative} {...x} o={o} features={report.judgements}/>)}</div>}
      {tab === 2 && <><Held m={m} o={o}/>{m.blocked.length > 0 && <p className="dv-lead">보류 때문에 고르지 않은 기록 {m.blocked.length}건: {m.blocked.map(p => sheetTitle(p.requirement)).join(', ')}</p>}</>}
    </div></>;
}

const TITLES: Record<DetailVariant, [string, string]> = {regions: ['부위별로 자세히 보기', '얼굴 부위마다 잰 값과 그 부위의 옛 기록을 함께 봅니다.'], board: ['한눈에 보는 측정 결과', '전체 숫자와 특징별 결과, 옛 기록을 차례로 봅니다.'],
  story: ['결과가 나온 과정', '어떻게 재고, 어떻게 판정하고, 어떤 기록을 찾았는지 순서대로 봅니다.'], tabs: ['자세한 정보', '측정값, 옛 기록, 보류한 항목을 나눠 봅니다.']};
export function DetailView({report, notice, variant, options = DETAIL_DEFAULTS}: {report: ResearchReport; notice?: string; variant: DetailVariant; options?: DetailOptions}) {
  const m = build(report, options), o = options, [title, sub] = TITLES[variant];
  return <section className={`dv dv-as-${variant}`} aria-labelledby="dv-title">
    <header className="dv-head"><h2 id="dv-title">{title}</h2><p>{sub}</p></header>
    {variant === 'regions' && <Regions report={report} m={m} o={o}/>}
    {variant === 'board' && <Board report={report} m={m} o={o}/>}
    {variant === 'story' && <Story report={report} m={m} o={o}/>}
    {variant === 'tabs' && <Tabs report={report} m={m} o={o}/>}
    {(variant === 'regions' || variant === 'board') && m.features.some(f => f.state !== 'confirmed') && <Section title="판정을 미룬 항목"><Held m={m} o={o}/>
      {m.blocked.length > 0 && <p className="dv-lead">보류 때문에 고르지 않은 기록 {m.blocked.length}건: {m.blocked.map(p => sheetTitle(p.requirement)).join(', ')}</p>}</Section>}
    {variant !== 'board' && <details className="dv-fold"><summary>전체 특징을 표로 보기</summary><FeatureTable m={m} o={o}/></details>}
    <Notes report={report} notice={notice}/>
  </section>;
}
