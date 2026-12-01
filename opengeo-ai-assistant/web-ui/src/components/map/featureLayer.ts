// Feature search results on the Leaflet map: one GeoJSON layer per chat response.

export const FIT_MAX_ZOOM = 15;
const FIT_PADDING: [number, number] = [24, 24];
const FEATURE_COLOR = '#d9480f';

export interface FeatureResult {
  type: 'Feature';
  id?: string | number;
  geometry: unknown;
  properties: Record<string, unknown>;
}

export interface FeatureCollectionData {
  type: 'FeatureCollection';
  features: FeatureResult[];
  layers: string[];
  layer_titles?: Record<string, string>;
  method?: string;
  returned?: number;
  next: string | null;
}

export function isFeatureCollection(value: unknown): value is FeatureCollectionData {
  const data = value as FeatureCollectionData | null;
  return (
    !!data &&
    data.type === 'FeatureCollection' &&
    Array.isArray(data.features) &&
    Array.isArray(data.layers)
  );
}

export function layerTitle(layer: string, titles?: Record<string, string>): string {
  return titles?.[layer] || layer;
}

/** "Flood reports (12)", or "Flood reports, Parcels (14)" for several layers. */
export function legendLabel(collection: FeatureCollectionData, count: number): string {
  const names = collection.layers.map((layer) => layerTitle(layer, collection.layer_titles));
  return `${names.join(', ')} (${count})`;
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

/** Popup body built with textContent only, so property values never become HTML. */
export function popupContent(
  feature: FeatureResult,
  titles?: Record<string, string>,
  doc: Document = document
): HTMLElement {
  const root = doc.createElement('div');
  root.className = 'feature-popup';
  const layer = String(feature.properties?._layer ?? '');
  if (layer) {
    const heading = doc.createElement('strong');
    heading.textContent = layerTitle(layer, titles);
    root.appendChild(heading);
  }
  const table = doc.createElement('table');
  for (const [name, value] of Object.entries(feature.properties ?? {})) {
    if (name.startsWith('_')) continue;
    const row = doc.createElement('tr');
    const key = doc.createElement('th');
    key.textContent = name;
    const cell = doc.createElement('td');
    cell.textContent = formatValue(value);
    row.append(key, cell);
    table.appendChild(row);
  }
  root.appendChild(table);
  return root;
}

/** Create the GeoJSON layer for a collection; popups are built on demand. */
export function createFeatureLayer(L: any, collection: FeatureCollectionData): any {
  const titles = collection.layer_titles;
  return L.geoJSON(collection, {
    style: () => ({ color: FEATURE_COLOR, weight: 2, fillOpacity: 0.2 }),
    pointToLayer: (_feature: unknown, latlng: unknown) =>
      L.circleMarker(latlng, { radius: 6, color: FEATURE_COLOR, fillOpacity: 0.6 }),
    onEachFeature: (feature: FeatureResult, layer: any) =>
      layer.bindPopup(() => popupContent(feature, titles)),
  });
}

/** Add another page of features to an existing layer. */
export function appendFeatures(layer: any, collection: FeatureCollectionData): void {
  layer.addData(collection);
}

/** Fit the map to the layer; an empty layer leaves the view unchanged. */
export function fitToLayer(map: any, layer: any, count: number): void {
  if (count === 0) return;
  const bounds = layer.getBounds();
  if (bounds?.isValid?.()) {
    map.fitBounds(bounds, { maxZoom: FIT_MAX_ZOOM, padding: FIT_PADDING });
  }
}
