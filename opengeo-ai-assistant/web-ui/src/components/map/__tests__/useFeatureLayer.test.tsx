import React from 'react';
import { act, render, renderHook, screen, fireEvent } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../../../i18n/I18nContext';
import FeatureLegend from '../FeatureLegend';
import type { FeatureCollectionData } from '../featureLayer';
import { useFeatureLayer, type FetchPage } from '../useFeatureLayer';

function page(ids: string[], next: string | null): FeatureCollectionData {
  return {
    type: 'FeatureCollection',
    features: ids.map((id) => ({
      type: 'Feature',
      id,
      geometry: { type: 'Point', coordinates: [-71.9, 45.4] },
      properties: { _layer: 'reports' },
    })),
    layers: ['reports'],
    layer_titles: { reports: 'Flood reports' },
    method: 'semantic',
    returned: ids.length,
    next,
  };
}

function fakes() {
  const layers: any[] = [];
  const L = {
    geoJSON: vi.fn((data: FeatureCollectionData) => {
      const layer = {
        features: [...data.features],
        addTo: vi.fn(),
        addData: vi.fn((more: FeatureCollectionData) => layer.features.push(...more.features)),
        getBounds: () => ({ isValid: () => true }),
      };
      layers.push(layer);
      return layer;
    }),
    circleMarker: vi.fn(),
  };
  const map = { removeLayer: vi.fn(), fitBounds: vi.fn() };
  return { L, map, layers };
}

function setup(response: any, fetchPage: FetchPage = vi.fn()) {
  const { L, map, layers } = fakes();
  const hook = renderHook(({ value }) => useFeatureLayer(map, L, value, fetchPage), {
    initialProps: { value: response },
  });
  return { hook, L, map, layers };
}

describe('useFeatureLayer', () => {
  it('draws map_data as one layer and fits the view', () => {
    const { hook, layers, map } = setup({ map_data: page(['1', '2'], null) });
    expect(layers).toHaveLength(1);
    expect(layers[0].addTo).toHaveBeenCalledWith(map);
    expect(map.fitBounds).toHaveBeenCalledTimes(1);
    expect(hook.result.current?.label).toBe('Flood reports (2)');
    expect(hook.result.current?.hasMore).toBe(false);
  });

  it('clears the layer when the next response has no map_data', () => {
    const { hook, layers, map } = setup({ map_data: page(['1'], null) });
    hook.rerender({ value: { response: 'Sentinel-2 imagery' } });
    expect(map.removeLayer).toHaveBeenCalledWith(layers[0]);
    expect(hook.result.current).toBeNull();
  });

  it('replaces the layer for a new feature response', () => {
    const { hook, layers, map } = setup({ map_data: page(['1'], null) });
    hook.rerender({ value: { map_data: page(['9'], null) } });
    expect(map.removeLayer).toHaveBeenCalledWith(layers[0]);
    expect(layers).toHaveLength(2);
  });

  it('removes the layer on unmount', () => {
    const { hook, layers, map } = setup({ map_data: page(['1'], null) });
    hook.unmount();
    expect(map.removeLayer).toHaveBeenCalledWith(layers[0]);
  });

  it('leaves the view unchanged for an empty collection', () => {
    const { map } = setup({ map_data: page([], null) });
    expect(map.fitBounds).not.toHaveBeenCalled();
  });

  it('appends the next page and updates the count', async () => {
    const fetchPage = vi.fn(async () => page(['3', '4'], null));
    const { hook, layers } = setup({ map_data: page(['1', '2'], 'cursor-1') }, fetchPage);
    expect(hook.result.current?.hasMore).toBe(true);
    await act(async () => {
      await hook.result.current?.loadMore();
    });
    expect(fetchPage).toHaveBeenCalledWith('cursor-1');
    expect(layers[0].features).toHaveLength(4);
    expect(hook.result.current?.label).toBe('Flood reports (4)');
    expect(hook.result.current?.hasMore).toBe(false);
  });

  it('discards a page that arrives after a new response', async () => {
    let resolve: (value: FeatureCollectionData) => void = () => {};
    const fetchPage = vi.fn(() => new Promise<FeatureCollectionData>((done) => (resolve = done)));
    const { hook, layers } = setup({ map_data: page(['1'], 'cursor-1') }, fetchPage);
    let pending: Promise<void> | undefined;
    act(() => {
      pending = hook.result.current?.loadMore();
    });
    hook.rerender({ value: { map_data: page(['9'], null) } });
    await act(async () => {
      resolve(page(['2'], null));
      await pending;
    });
    expect(layers[1].features.map((f: any) => f.id)).toEqual(['9']);
    expect(layers[0].addData).not.toHaveBeenCalled();
    expect(hook.result.current?.label).toBe('Flood reports (1)');
  });

  it('keeps the features and shows an error when loading fails', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const fetchPage = vi.fn(async () => {
      throw new Error('503');
    });
    const { hook, layers, map } = setup({ map_data: page(['1'], 'cursor-1') }, fetchPage);
    await act(async () => {
      await hook.result.current?.loadMore();
    });
    expect(hook.result.current?.error).toBe(true);
    expect(hook.result.current?.label).toBe('Flood reports (1)');
    expect(map.removeLayer).not.toHaveBeenCalledWith(layers[0]);
    expect(warn).toHaveBeenCalled();
    warn.mockRestore();
  });
});

describe('FeatureLegend', () => {
  it('shows the label, the load more button and the error', () => {
    const loadMore = vi.fn(async () => {});
    render(
      <I18nProvider>
        <FeatureLegend
          state={{
            label: 'Flood reports (12)',
            hasMore: true,
            loading: false,
            error: true,
            loadMore,
          }}
        />
      </I18nProvider>
    );
    expect(screen.getByText('Flood reports (12)')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button'));
    expect(loadMore).toHaveBeenCalled();
  });

  it('renders nothing without results', () => {
    const { container } = render(
      <I18nProvider>
        <FeatureLegend state={null} />
      </I18nProvider>
    );
    expect(container).toBeEmptyDOMElement();
  });
});
