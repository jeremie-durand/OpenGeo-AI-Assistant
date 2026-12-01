// Lifecycle of the feature search layer: one layer per chat response, plus "Load more".

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  appendFeatures,
  createFeatureLayer,
  fitToLayer,
  isFeatureCollection,
  legendLabel,
  type FeatureCollectionData,
} from './featureLayer';

export type FetchPage = (cursor: string) => Promise<FeatureCollectionData>;

export interface FeatureLayerState {
  label: string;
  hasMore: boolean;
  loading: boolean;
  error: boolean;
  loadMore: () => Promise<void>;
}

interface Shown {
  collection: FeatureCollectionData;
  count: number;
  next: string | null;
  loading: boolean;
  error: boolean;
}

/**
 * Draw `response.map_data` as one GeoJSON layer. Every new response removes the
 * previous layer (with or without `map_data`); a page loaded for an older
 * response is discarded.
 */
export function useFeatureLayer(
  map: any,
  L: any,
  response: any,
  fetchPage: FetchPage
): FeatureLayerState | null {
  const layerRef = useRef<any>(null);
  const seqRef = useRef(0);
  const [shown, setShown] = useState<Shown | null>(null);

  useEffect(() => {
    seqRef.current += 1;
    if (layerRef.current && map) map.removeLayer(layerRef.current);
    layerRef.current = null;
    const data = response?.map_data;
    if (!map || !L || !isFeatureCollection(data)) {
      setShown(null);
      return;
    }
    const layer = createFeatureLayer(L, data);
    layer.addTo(map);
    layerRef.current = layer;
    fitToLayer(map, layer, data.features.length);
    setShown({
      collection: data,
      count: data.features.length,
      next: data.next,
      loading: false,
      error: false,
    });
  }, [map, L, response]);

  useEffect(
    () => () => {
      if (layerRef.current && map) map.removeLayer(layerRef.current);
    },
    [map]
  );

  const loadMore = useCallback(async () => {
    if (!shown?.next || shown.loading) return;
    const seq = seqRef.current;
    setShown((current) => (current ? { ...current, loading: true, error: false } : current));
    try {
      const page = await fetchPage(shown.next);
      if (seq !== seqRef.current || !layerRef.current) return;
      appendFeatures(layerRef.current, page);
      setShown((current) =>
        current
          ? {
              ...current,
              count: current.count + page.features.length,
              next: page.next,
              loading: false,
            }
          : current
      );
    } catch (error) {
      console.warn('Feature search: the next page could not be loaded', error);
      if (seq !== seqRef.current) return;
      setShown((current) => (current ? { ...current, loading: false, error: true } : current));
    }
  }, [fetchPage, shown]);

  if (!shown) return null;
  return {
    label: legendLabel(shown.collection, shown.count),
    hasMore: !!shown.next,
    loading: shown.loading,
    error: shown.error,
    loadMore,
  };
}
