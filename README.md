# OpenGeo AI Assistant (OpenGAA)

An open-source, AI-powered geospatial assistant for exploring, analyzing, and visualizing Earth data using natural language queries. This project is based on the original Earth Copilot by Microsoft, but is Azure-free.

## Project Description

OpenGeo AI Assistant enables users to:

- Search and visualize satellite and geospatial data collections with natural language
- Run locally via Docker, without any Azure dependencies
- Extend and customize backend and frontend modules for new data sources or workflows

The project is inspired by and reuses open source patterns from [Earth Copilot](https://github.com/microsoft/Earth-Copilot), but is not affiliated with or endorsed by Microsoft. See the credit section below for attribution.

## Differences from the Original Project

This project extends and adapts the original Earth Copilot codebase with the following changes:

- Removed all dependencies to Microsoft Azure tools:
  - Azure OpenAI -> LLM is now decided by the user with `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` environemnt variables
  - Azure Maps -> Leaflet and other open-source tools

- Implemented custom large language model (LLM) options instead of relying solely on OpenAI
- Implemented Open-Meteo API

## Quick Deploy

See [QUICK_DEPLOY.md](QUICK_DEPLOY.md)

## Security

See [SECURITY.md](SECURITY.md) for the vulnerability reporting policy.

**Production deployments must:**

1. Set `ENABLE_AUTH=true` and generate a strong API key (`openssl rand -hex 32`) — the default `ENABLE_AUTH=false` is for local development only
2. Set `CORS_ORIGINS` to your specific frontend domain — the default wildcard (`*`) must not be used in production

## Vector search

The assistant finds STAC collections by meaning, so a question in French or
English can reach any collection the map can render, including those of your own
`STAC_API_URL`. It works with no configuration: the backend image bundles a
multilingual embedding model and builds a Parquet index at startup. Set
`VECTOR_SEARCH_ENABLED=false` to turn it off. Every setting is documented in the
"Vector search" section of [`.env.example`](.env.example).

`VECTOR_SEARCH_URL` chooses where the vectors live:

| URL | Backend | Writes |
|---|---|---|
| empty, `file://...parquet` | Parquet file read with DuckDB | managed or external |
| `s3://...parquet`, `https://...parquet` | remote Parquet file | read-only |
| `postgresql://` | PostgreSQL with pgvector and PostGIS | managed or external |
| `mongodb://`, `mongodb+srv://` | MongoDB `$vectorSearch` | managed or external |
| other `http(s)://` | your own HTTP retriever | read-only |

In `managed` mode (the default) the assistant builds and refreshes its own index.
In `external` mode it only reads documents you maintain, which must follow the
contract below. `/api/health` shows the `vector_search` status (`ready`,
`building`, `degraded` or `disabled`) without affecting the overall health.

The index builds in the background at startup and refreshes every 24 hours. To
build it, export it or check it by hand:

```bash
docker compose run --rm backend python -m services.vector_search.cli build
docker compose run --rm backend python -m services.vector_search.cli export --out /app/data/index.parquet
docker compose run --rm backend python -m services.vector_search.cli status
```

`build` prints how many documents were added, updated, unchanged and removed, and a
second run with no catalog change re-embeds nothing. An exported file follows the
Parquet contract below and can be served with `VECTOR_SEARCH_URL=file://...` and
`VECTOR_SEARCH_MODE=external`.

### Dataset search API

`POST /api/datasets/search` finds collections by meaning without calling the LLM.
It is rate limited like the other search routes (`RATE_LIMIT_SEARCH`) and needs
the `X-Api-Key` header when `ENABLE_AUTH=true`.

```bash
curl -X POST http://localhost:8000/api/datasets/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "intensité des feux de forêt", "k": 5,
       "bbox": [-125.0, 24.0, -66.0, 50.0], "datetime": "2020-01-01/.."}'
```

```json
{"results": [
  {"id": "mtbs", "title": "MTBS: Monitoring Trends in Burn Severity",
   "score": 0.78, "renderable": true, "source": "planetary_computer"}
]}
```

- `query`: 1 to 500 characters (required); `k`: 1 to 50, default 10.
- `bbox`: `[west, south, east, north]` in EPSG:4326, with west < east (split a
  search across the antimeridian into two requests); only collections whose extent
  intersects it are returned.
- `datetime`: an RFC 3339 instant or interval, `..` for an open end; only
  collections whose time range overlaps it are returned.
- `renderable` says whether the map can display the collection; `source` is
  `planetary_computer`, `private_stac` or `external`.
- Invalid input returns 422. While vector search is disabled, building or degraded,
  the endpoint returns 503 with the reason; when the backend fails during a
  request it returns 503 with a generic message and logs the details.

### Parquet contract

| Column | Type | Notes |
|---|---|---|
| `id` | string | STAC collection id |
| `title`, `description` | string | |
| `embedding` | list of float | same model and dimension as `EMBEDDING_MODEL` |
| `minx`, `miny`, `maxx`, `maxy` | double | extent in EPSG:4326; all null means global; `minx > maxx` crosses the antimeridian |
| `start_datetime`, `end_datetime` | timestamp with time zone | null means open-ended |

Managed files also hold `model`, `content_hash` and `source`. Scores are
`(1 + cosine similarity) / 2`, from 0 to 1. For `s3://` files, credentials come
from the standard `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
`AWS_SESSION_TOKEN`, `AWS_REGION` and `AWS_ENDPOINT_URL` variables.

### PostgreSQL

The database needs the `vector` (pgvector) and `postgis` extensions. In managed
mode the assistant creates them if it is allowed to, then creates and fills its own
table, `VECTOR_SEARCH_TABLE` (default `opengeo.collection_embeddings`), and touches
nothing else. If the database user cannot create extensions or schemas, have an
administrator run this once:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE SCHEMA IF NOT EXISTS opengeo AUTHORIZATION <assistant_user>;
```

In external mode the assistant only reads a view (or table) named
`opengeo_search_collections`, for example:

```sql
CREATE VIEW opengeo_search_collections AS
SELECT collection_id AS id,
       title,
       description,
       embedding::vector(384) AS embedding,   -- same model as EMBEDDING_MODEL
       footprint AS geom,                     -- geometry in EPSG:4326, NULL = global
       start_date AS start_datetime,          -- timestamptz, NULL = open
       end_date AS end_datetime
FROM my_catalog;
```

At startup the assistant checks the view's columns and compares the vector
dimension with the embedding model, and reports vector search as degraded in
`/api/health` if they don't match.

### MongoDB

`$vectorSearch` needs MongoDB Atlas, or MongoDB Community 8.2+ with `mongot`
(`mongodb/mongodb-atlas-local` works for local testing). The database is the one in
the URL path (`opengeo` when there is none), the collection is
`VECTOR_SEARCH_COLLECTION` and the vector search index is
`VECTOR_SEARCH_MONGO_INDEX`. In managed mode the assistant creates the index and
waits until it is queryable.

In external mode every document must carry these fields:

| Field | Type | Notes |
|---|---|---|
| `id`, `title`, `description` | string | |
| `embedding` | array of numbers | same model and dimension as `EMBEDDING_MODEL` |
| `minx`, `miny`, `maxx`, `maxy` | number | always present; global is `-180, -90, 180, 90`; an extent crossing the antimeridian is stored as `-180` to `180` in longitude |
| `start_datetime`, `end_datetime` | date | always present; open ends are `0001-01-01T00:00:00Z` and `9999-12-31T23:59:59Z` |

Example index definition (`type: "vectorSearch"`):

```json
{
  "fields": [
    {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"},
    {"type": "filter", "path": "minx"},
    {"type": "filter", "path": "miny"},
    {"type": "filter", "path": "maxx"},
    {"type": "filter", "path": "maxy"},
    {"type": "filter", "path": "start_datetime"},
    {"type": "filter", "path": "end_datetime"}
  ]
}
```

### Your own HTTP retriever

Point `VECTOR_SEARCH_URL` at any `http(s)://` endpoint that is not a `.parquet` file
to let your own search service rank collections. No embedding model is loaded:
your service receives the text. The assistant sends:

```http
POST <VECTOR_SEARCH_URL>
Authorization: Bearer <VECTOR_SEARCH_API_KEY>    (only when set)
Content-Type: application/json

{"query": "burn severity", "k": 10, "kind": "collections",
 "bbox": [-79.8, 45.0, -57.1, 62.6], "datetime": "2001-01-01/2001-12-31"}
```

`bbox` and `datetime` are only present when the caller filters. Answer with
results ordered best first, where a higher `score` means more relevant (scores are
passed on unchanged):

```json
{"results": [{"id": "mtbs", "score": 0.82, "title": "MTBS burn severity"}]}
```

A non-2xx status, an invalid body or no answer within
`VECTOR_SEARCH_TIMEOUT_SECONDS` counts as unavailable, and the assistant falls back
to its previous behaviour. A minimal service:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Search(BaseModel):
    query: str
    k: int = 10
    kind: str = "collections"
    bbox: list[float] | None = None
    datetime: str | None = None


@app.post("/search")
def search(request: Search) -> dict:
    hits = my_ranker(request.query, request.k, request.bbox, request.datetime)
    return {"results": [{"id": h.id, "score": h.score, "title": h.title} for h in hits]}
```

## Feature search

The assistant can also search your own map features (parcels, reports,
inspection notes...) and draw the matches on the map, for questions like
"find the flood reports near Sherbrooke" or "parcels larger than 2 ha zoned
agricultural in Magog". It is off until you configure one of two sources, and
everything else keeps working as before. Every setting is in the "Feature search"
section of [`.env.example`](.env.example).

- **Semantic search** (by meaning): set `VECTOR_FEATURES_URL` to where your
  features and their embeddings live, with the same schemes as `VECTOR_SEARCH_URL`
  (GeoParquet file, PostgreSQL, MongoDB or your own HTTP retriever). When it is
  empty, `VECTOR_SEARCH_URL` is reused if it is PostgreSQL, MongoDB or the HTTP
  retriever. The similarity search always runs inside your store, which the
  assistant only reads: your data is never copied into the assistant.
- **Structured search** (by conditions): set `VECTOR_API_URL` to an OGC API
  Features server (TiPg, pygeoapi, GeoServer...). The LLM writes a CQL2 text
  `filter` (`filter-lang=cql2-text`), sent with the place's `bbox` and `datetime`
  as separate query parameters; when the server publishes `/queryables`, property
  names are checked against them before the request is sent. No embeddings are
  needed.

The router sends a question to feature search when it names one of your layers by
id or title (a one-word layer name never takes a question that also names a
satellite collection keyword), or when its LLM step picks one of your layers;
questions carrying a feature id block ("Parcel ID: …") keep their existing route.
Give layers the titles users say ("Flood reports" rather than `fr_2024_v2`):
titles come from the PostgreSQL `opengeo_search_feature_layers` view, the HTTP
retriever's layer list or the OGC collection titles (an OGC collection with no
title, or titled with its id as TiPg does, is shown from its id without the
`public.` schema: `public.flood_reports` becomes "Flood reports"); on Parquet and MongoDB the
layer id is the name the router matches, so make it a readable phrase such as
`flood reports`. The answer summarises the top matches using
only their `properties`, which are sent to the configured LLM provider: expose in
`properties` only what users may see. `/api/health` shows `checks.feature_search`
(status, backend, layers, reason) without affecting the overall health.

Results come back in `map_data` of the `/api/query` response as a GeoJSON
`FeatureCollection` (`layers`, `layer_titles`, `method`, `returned`, `next`).
Pages hold `FEATURE_SEARCH_PAGE_SIZE` features (default 50, at most 200), a search
returns at most `FEATURE_SEARCH_MAX_RESULTS` (default 500, at most 999 on MongoDB),
and geometries are simplified on the server (a semantic page is shortened if it
would exceed 5 MB, the rest stays reachable with "Load more").
`VECTOR_SEARCH_ENABLED=false` turns semantic feature search off as well. The map shows one layer with popups, fits it, and offers "Load more",
which calls `POST /api/features/search` with the `next` cursor (no LLM call, same
rate limit and auth as `/api/datasets/search`; 422 for a bad cursor, 503 when the
source is unavailable).

### Feature contract

| Field | Type | Notes |
|---|---|---|
| `id` | string | unique within its layer |
| `layer` | string | layer id |
| `text` | string | what is embedded and searched; never shown or sent to the LLM |
| `embedding` | vector / list of float | same model and dimension as `EMBEDDING_MODEL` |
| `geom` | geometry in EPSG:4326 | PostGIS geometry, WKB in Parquet, GeoJSON in MongoDB |
| `datetime` | timestamp, optional | used by time filters; undated features never match one |
| `properties` | JSON object | the only content shown to users and the LLM |

Parquet files and MongoDB documents also carry the feature's bounding box as
numbers `minx`, `miny`, `maxx`, `maxy`; on these two backends the spatial filter
matches that box (it can include a feature whose box, but not its shape, touches
the area), while PostgreSQL tests the exact geometry. On MongoDB, a feature
crossing the antimeridian is stored with `minx = -180` and `maxx = 180`.

### Embedding your features

`embed-features` computes the embeddings with the configured model. It works in
batches, can be re-run safely, and only embeds rows whose text or model changed:

```bash
# PostgreSQL or MongoDB (uses VECTOR_FEATURES_URL)
docker compose run --rm backend python -m services.vector_search.cli embed-features
# Parquet: raw features in, contract file out
docker compose run --rm backend python -m services.vector_search.cli embed-features \
  --source /app/data/features_raw.parquet --out /app/data/features.parquet
```

It prints added, updated, unchanged and removed counts. It refuses the HTTP
retriever, whose service embeds its own features.

**PostgreSQL.** Expose the text to embed in a view; the command fills its own
table `opengeo.feature_embeddings` and never writes your tables. Then join both in
the view the assistant searches:

```sql
CREATE VIEW opengeo_feature_source AS
SELECT 'reports' AS layer, report_id::text AS id, title || ' ' || body AS text
FROM flood_reports;

-- after the first embed-features run:
CREATE VIEW opengeo_search_features AS
SELECT r.report_id::text AS id, 'reports' AS layer, r.title || ' ' || r.body AS text,
       e.embedding::vector(384) AS embedding,       -- same model as EMBEDDING_MODEL
       r.geom,                                      -- geometry(…, 4326)
       r.reported_at AS datetime,
       jsonb_build_object('title', r.title, 'street', r.street) AS properties
FROM flood_reports r
JOIN opengeo.feature_embeddings e ON e.layer = 'reports' AND e.id = r.report_id::text;

-- optional: titles and descriptions the router uses
CREATE VIEW opengeo_search_feature_layers AS
SELECT 'reports' AS layer, 'Flood reports' AS title,
       'Citizen reports of flooded streets and basements' AS description;
```

A model change re-embeds every row into a staging table and swaps it in with one
transaction, so searches never mix two models; only one run can happen at a time.
On large tables, add an HNSW index on the same cast as your view (the column is an
untyped `vector`, so the index needs the cast); the search uses it:

```sql
CREATE INDEX ON opengeo.feature_embeddings
  USING hnsw ((embedding::vector(384)) vector_cosine_ops);
```

Drop it before switching to a model with another dimension, then recreate it with
the new size (and update the cast in your view).

**Parquet.** The input needs `id`, `layer`, `text` and `geom` (WKB), and may have
`datetime` and `properties` (a JSON string). The output adds `embedding`,
`content_hash`, `model` and `minx..maxy`, reuses the vectors of unchanged rows from
the previous output, skips rows with an unusable geometry or a duplicate
`(layer, id)`, and replaces the file atomically. Serve it with
`VECTOR_FEATURES_URL=file:///app/data/features.parquet` (or upload it to S3/HTTP).

**MongoDB.** Documents need `id`, `layer`, `text`, `geom` (GeoJSON) and
`properties`; the command sets `embedding`, `content_hash`, `model` and the bbox
fields in place. Create the vector search index on `VECTOR_FEATURES_COLLECTION`
(default `opengeo_search_features`) named `VECTOR_FEATURES_MONGO_INDEX` (default
`opengeo_feature_index`), with these filter fields:

```json
{
  "fields": [
    {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"},
    {"type": "filter", "path": "layer"},
    {"type": "filter", "path": "minx"},
    {"type": "filter", "path": "miny"},
    {"type": "filter", "path": "maxx"},
    {"type": "filter", "path": "maxy"},
    {"type": "filter", "path": "datetime"}
  ]
}
```

A model change on MongoDB re-embeds documents batch by batch, so searches mix both
models until the run ends; when the dimension changes, recreate the index first.

### Your own HTTP retriever for features

The HTTP retriever used for collections also serves features. Feature searches
send `"kind": "features"`:

```json
{"query": "flood reports", "k": 50, "offset": 0, "kind": "features",
 "bbox": [-72.05, 45.33, -71.8, 45.48], "datetime": "2024-01-01/..",
 "layers": ["reports"]}
```

Answer with features best first; `id`, `layer`, `score` and a GeoJSON `geometry`
are required, `properties` and `datetime` optional:

```json
{"results": [{"id": "r1", "layer": "reports", "score": 0.82,
  "geometry": {"type": "Point", "coordinates": [-71.9, 45.4]},
  "properties": {"title": "Basement flooded"}}]}
```

The layer list is requested with `{"kind": "feature_layers"}` and answered with
`{"layers": [{"layer": "reports", "title": "Flood reports", "description": "…"}]}`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md)

## Future Features

Semantic (vector-based) search over STAC collections is now built in; see
[Vector search](#vector-search).

The `opengeo-ai-assistant/mcp-server` directory contains code and configuration for an optional Model Context Protocol (MCP) server. This server is designed for advanced AI/LLM context management, agent orchestration, and integration with external tools or workflows. It is not required for basic usage or local deployments, but can be used if you need multi-agent coordination, persistent conversation context, or a backend bridge for complex AI workflows.

## License

See [LICENSE.txt](LICENSE.txt). Third-party material bundled in the Docker images,
such as the vector search embedding model, is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits & Acknowledgments

This project is based on the open-source Earth Copilot project originally published by Microsoft.

For more information, see the official presentation:
[Satya Nadella introduces NASA Earth Copilot 1.0 at Microsoft Ignite 2024](https://www.linkedin.com/posts/microsoft_msignite-activity-7265061510635241472-CAYx/?utm_source=share&utm_medium=member_desktop)

The code, architecture, and documentation are inspired by the initial open-source repository. Thanks to all contributors of the original project. [See original repository](https://github.com/microsoft/Earth-Copilot/tree/main)

Earth Copilot was developed by Melisa Bardhi and advised by Juan Carlos Lopez.

The original Earth Copilot project involved contributions and collaboration from:

- Microsoft Planetary Computer  
- NASA  
- Microsoft team members including Juan Carlos Lopez, Jocelynn Hartwig, Minh Nguyen, and Matt Morrell.

This project is an independent work and is not affiliated with, endorsed by, or sponsored by Microsoft or NASA.
