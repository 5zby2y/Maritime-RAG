import { countActiveFilters, vtsStore, type VtsState } from '../../lib/vtsStore';
import type { VtsPanelKey } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  sessionId: string | null;
}

interface RailItem {
  key: Exclude<VtsPanelKey, null>;
  icon: string;
  label: string;
  title: string;
  badge?: number;
  dot?: boolean;
  group: 'ais' | 'ops' | 'util';
}

export default function VtsIconRail({ state, sessionId }: Props) {
  const filterCount = countActiveFilters(state.aisFilters);
  const items: RailItem[] = [
    {
      key: 'vessels',
      icon: 'ais',
      label: '船位',
      title: '船位态势（默认首页）：船舶搜索、筛选与历史轨迹',
      badge: filterCount || undefined,
      group: 'ais',
    },
    {
      key: 'area',
      icon: 'rectSelect',
      label: '空间',
      title: '空间分析：自定义区域、密度网格、进出停留、时空对比与分析报告',
      dot: Boolean(state.analysisRect || state.spatialGridVisible || state.deltaLayerVisible),
      group: 'ais',
    },
    {
      key: 'fleet',
      icon: 'bookmark',
      label: '船队',
      title: '我的船舶：收藏固定船舶与多船对比',
      badge: state.pinnedVessels.length || undefined,
      group: 'ais',
    },
    {
      key: 'weather',
      icon: 'typhoon',
      label: '气象',
      title: '气象海况：ERA5 风浪涌图层与台风专题',
      dot: (state.typhoonVisible && state.typhoonTrack.length > 0) || state.weatherField !== 'none',
      group: 'ais',
    },
    {
      key: 'route',
      icon: 'route',
      label: '航线',
      title: '航线规划：吴淞口 S-100 本船参数、会遇他船、禁航区与候选航线',
      badge: state.plans.length || undefined,
      group: 'ops',
    },
    {
      key: 'decisions',
      icon: 'audit',
      label: '决策',
      title: '决策中心：安全校验与审批留痕',
      badge: state.decisionsTotal || undefined,
      group: 'ops',
    },
    {
      key: 'layers',
      icon: 'layers',
      label: '图层',
      title: '图层管理：底图、电子海图、船舶与气象图层',
      group: 'util',
    },
  ];

  const aisItems = items.filter((i) => i.group === 'ais');
  const opsItems = items.filter((i) => i.group === 'ops');
  const utilItems = items.filter((i) => i.group === 'util');

  const renderBtn = (item: RailItem) => {
    const active = state.activePanel === item.key;
    return (
      <button
        key={item.key}
        type="button"
        className={active ? 'vts-rail-btn active' : 'vts-rail-btn'}
        aria-pressed={active}
        title={active ? `收起${item.label}面板` : item.title}
        onClick={() => vtsStore.setActivePanel(item.key, sessionId)}
      >
        <Icon name={item.icon} />
        <span>{item.label}</span>
        {item.badge != null && item.badge > 0 && (
          <em className="vts-rail-badge">{item.badge > 99 ? '99+' : item.badge}</em>
        )}
        {item.dot && !item.badge && <em className="vts-rail-dot" />}
      </button>
    );
  };

  return (
    <nav className="vts-rail" aria-label="主工作区导航">
      <button
        type="button"
        className="vts-rail-brand"
        onClick={() => {
          if (state.mode === 's100') vtsStore.flyToWusong();
          else vtsStore.flyToAisCoverage();
        }}
        title={state.mode === 's100' ? '定位至吴淞口 S-100 海图区' : '定位至历史 AIS 船舶全覆盖海域'}
      >
        <Icon name="ship" />
      </button>

      <div className="vts-rail-group">{aisItems.map(renderBtn)}</div>
      <div className="vts-rail-sep" aria-hidden="true" />
      <div className="vts-rail-group">{opsItems.map(renderBtn)}</div>
      <div className="vts-rail-spacer" />
      <div className="vts-rail-sep" aria-hidden="true" />
      <div className="vts-rail-group">{utilItems.map(renderBtn)}</div>
    </nav>
  );
}
