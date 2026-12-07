// Legend entry for the feature search layer, with "Load more" while a cursor remains.

import React from 'react';
import { useI18n } from '../../i18n/I18nContext';
import type { FeatureLayerState } from './useFeatureLayer';
import './FeatureLegend.css';

export default function FeatureLegend({ state }: { state: FeatureLayerState | null }) {
  const { t } = useI18n();
  if (!state) return null;
  return (
    <div className="feature-legend" role="region" aria-label={t('features.legendTitle')}>
      <span className="feature-legend-swatch" aria-hidden="true" />
      <span className="feature-legend-label">{state.label}</span>
      {state.hasMore && (
        <button type="button" onClick={state.loadMore} disabled={state.loading}>
          {state.loading ? t('features.loading') : t('features.loadMore')}
        </button>
      )}
      {state.error && (
        <span className="feature-legend-error" role="alert">
          {t('features.loadError')}
        </span>
      )}
    </div>
  );
}
