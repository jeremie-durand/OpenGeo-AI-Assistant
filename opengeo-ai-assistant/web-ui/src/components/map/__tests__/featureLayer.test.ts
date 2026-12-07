import { describe, expect, it, vi } from 'vitest';
import {
  FIT_MAX_ZOOM,
  appendFeatures,
  createFeatureLayer,
  fitToLayer,
  isFeatureCollection,
  legendLabel,
  popupContent,
  type FeatureCollectionData,
} from '../featureLayer';

const collection: FeatureCollectionData = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      id: '1',
      geometry: { type: 'Point', coordinates: [-71.9, 45.4] },
      properties: { name: 'Flood A', depth_cm: 12, _layer: 'reports', _score: 0.9 },
    },
  ],
  layers: ['reports'],
  layer_titles: { reports: 'Flood reports' },
  method: 'semantic',
  returned: 1,
  next: null,
};

function fakeLeaflet() {
  const layer = {
    added: [] as unknown[],
    addData: vi.fn((data: unknown) => layer.added.push(data)),
    getBounds: vi.fn(() => ({ isValid: () => true })),
  };
  const L = {
    options: null as any,
    geoJSON: vi.fn((data: unknown, options: any) => {
      L.options = options;
      layer.added.push(data);
      return layer;
    }),
    circleMarker: vi.fn(() => ({ kind: 'marker' })),
  };
  return { L, layer };
}

describe('popupContent', () => {
  it('shows the layer title and properties, hiding internal fields', () => {
    const popup = popupContent(collection.features[0], collection.layer_titles);
    expect(popup.querySelector('strong')?.textContent).toBe('Flood reports');
    const names = [...popup.querySelectorAll('th')].map((cell) => cell.textContent);
    expect(names).toEqual(['name', 'depth_cm']);
    expect(popup.textContent).not.toContain('0.9');
  });

  it('shows markup literally and creates no element from it', () => {
    const payload = '<img src=x onerror=alert(1)>';
    const feature = {
      ...collection.features[0],
      properties: { [payload]: payload, _layer: 'reports' },
    };
    const popup = popupContent(feature);
    expect(popup.querySelector('img')).toBeNull();
    expect(popup.querySelector('td')?.textContent).toBe(payload);
    expect(popup.querySelector('th')?.textContent).toBe(payload);
  });

  it('formats objects and empty values', () => {
    const feature = {
      ...collection.features[0],
      properties: { tags: ['a', 'b'], missing: null },
    };
    const cells = [...popupContent(feature).querySelectorAll('td')].map((c) => c.textContent);
    expect(cells).toEqual(['["a","b"]', '']);
  });
});

describe('legendLabel', () => {
  it('names the layer titles and the count', () => {
    expect(legendLabel(collection, 12)).toBe('Flood reports (12)');
    expect(legendLabel({ ...collection, layers: ['reports', 'parcels'] }, 14)).toBe(
      'Flood reports, parcels (14)'
    );
  });
});

describe('feature layer', () => {
  it('creates one GeoJSON layer with popups and circle markers', () => {
    const { L, layer } = fakeLeaflet();
    expect(createFeatureLayer(L, collection)).toBe(layer);
    expect(L.geoJSON).toHaveBeenCalledWith(collection, expect.any(Object));
    const bound = { bindPopup: vi.fn() };
    L.options.onEachFeature(collection.features[0], bound);
    const builder = bound.bindPopup.mock.calls[0][0];
    expect(builder().querySelector('strong').textContent).toBe('Flood reports');
    L.options.pointToLayer(collection.features[0], [45.4, -71.9]);
    expect(L.circleMarker).toHaveBeenCalled();
  });

  it('appends another page to the same layer', () => {
    const { L, layer } = fakeLeaflet();
    createFeatureLayer(L, collection);
    appendFeatures(layer, collection);
    expect(layer.added).toHaveLength(2);
  });

  it('fits to the results with a maximum zoom, and never for an empty page', () => {
    const { layer } = fakeLeaflet();
    const map = { fitBounds: vi.fn() };
    fitToLayer(map, layer, 0);
    expect(map.fitBounds).not.toHaveBeenCalled();
    fitToLayer(map, layer, 1);
    expect(map.fitBounds).toHaveBeenCalledWith(expect.anything(), {
      maxZoom: FIT_MAX_ZOOM,
      padding: [24, 24],
    });
  });

  it('recognises a feature collection', () => {
    expect(isFeatureCollection(collection)).toBe(true);
    expect(isFeatureCollection({ type: 'Feature' })).toBe(false);
    expect(isFeatureCollection(null)).toBe(false);
    expect(isFeatureCollection({ type: 'FeatureCollection', features: [] })).toBe(false);
  });
});
