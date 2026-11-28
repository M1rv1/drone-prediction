import { Fragment, useEffect, useMemo, useState } from 'react'
import { ComposableMap, Geographies, Geography, Marker, ZoomableGroup } from 'react-simple-maps'
import { getHeatmapColor } from '../heatmap'
import { normalizeRegionName } from '../regionNames'
import satelliteAsset from '../assets/satellite.svg'

const geoUrl = '/maps/russia_regions.geojson'
const mapOnlyRegionsGeoUrl = '/maps/map_only_regions.geojson'
const unavailableColor = '#D8D8D2'
const tooManyAttacksColor = '#000000'
type Prediction = { region: string; probability: number }
type Region = { type: 'Feature'; properties: { region?: string }; geometry: { type: string; coordinates: unknown } }
const tooManyAttacksRegionNames = new Set([
  'Воронежская область',
  'Ростовская область',
  'Краснодарский край',
  'Белгородская область',
  'Запорожская область',
  'Донецкая область',
  'Луганская область',
  'Херсонская область',
  'Республика Крым',
  'Севастополь',
])
const excludedRegionNames = new Set([
  'Белгородская область',
  'Краснодарский край',
  'Ростовская область',
  'Воронежская область',
  'Донецкая Народная Республика',
  'Луганская Народная Республика',
  'Запорожская область',
  'Херсонская область',
  'ДНР',
  'ЛНР',
  'Донецкая область',
  'Луганская область',
  'Новые регионы РФ',
])
const noForecastRegionNames = new Set([
  'Республика Крым',
  'Севастополь',
  'Крым',
  'Чукотский автономный округ',
  'Чукотский АО',
  'Чукотка',
])

function isExcludedRegion(name: string): boolean {
  return excludedRegionNames.has(name)
    || [...excludedRegionNames].some(
      excludedName => normalizeRegionName(excludedName) === normalizeRegionName(name),
    )
}

function isNoForecastRegion(name: string): boolean {
  return [...noForecastRegionNames].some(
    excludedName => normalizeRegionName(excludedName) === normalizeRegionName(name),
  )
}

function isTooManyAttacksRegion(name: string): boolean {
  return [...tooManyAttacksRegionNames].some(
    regionName => normalizeRegionName(regionName) === normalizeRegionName(name),
  )
}

function getPolygons(feature: Region): number[][][][] {
  const c = feature.geometry.coordinates
  if (feature.geometry.type === 'Polygon') return [c as number[][][]]
  if (feature.geometry.type === 'MultiPolygon') return c as number[][][][]
  return []
}

// Render the selected region independently, fitting its full geometry into the dialog.
function RegionShape({ feature, fill, crossed, noData }: { feature: Region; fill: string; crossed: boolean; noData: boolean }) {
  const { path, viewBox } = useMemo(() => {
    const polygons = getPolygons(feature)
    const all = polygons.flat(2)
    if (!all.length) return { path: '', viewBox: '0 0 600 350' }
    // Web Mercator projection. Normalize longitudes around the region's first point.
    const anchor = all[0][0]
    const project = ([longitude, latitude]: number[]) => {
      const lon = longitude - 360 * Math.round((longitude - anchor) / 360)
      const lat = Math.max(-85, Math.min(85, latitude)) * Math.PI / 180
      return [lon * Math.PI / 180, -Math.log(Math.tan(Math.PI / 4 + lat / 2))]
    }
    const points = all.map(project)
    const xs = points.map(p => p[0]); const ys = points.map(p => p[1])
    const minX = Math.min(...xs), maxX = Math.max(...xs)
    const minY = Math.min(...ys), maxY = Math.max(...ys)
    const w = Math.max(maxX - minX, 0.00001), h = Math.max(maxY - minY, 0.00001)
    const scale = Math.min(530 / w, 280 / h)
    const offsetX = (600 - w * scale) / 2
    const offsetY = (350 - h * scale) / 2
    const d = polygons.map(polygon => polygon.map(ring => ring.map((point, i) => {
      const [x, y] = project(point)
      return `${i === 0 ? 'M' : 'L'}${((x - minX) * scale + offsetX).toFixed(2)},${((y - minY) * scale + offsetY).toFixed(2)}`
    }).join(' ') + ' Z').join(' ')).join(' ')
    return { path: d, viewBox: '0 0 600 350' }
  }, [feature])
  return (
    <svg viewBox={viewBox} className="region-preview" role="img" aria-label={`Контур региона ${feature.properties.region ?? ''}`}>
      <defs>
        <pattern id="attack-hatch-preview" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
          <line x1="0" y1="0" x2="0" y2="5" stroke="#263b50" strokeWidth="1.5" />
        </pattern>
        <pattern id="no-data-hatch-preview" width="5" height="5" patternUnits="userSpaceOnUse">
          <line x1="0" y1="2.5" x2="5" y2="2.5" stroke="#263b50" strokeWidth="1.5" />
        </pattern>
      </defs>
      <path d={path} fill={noData ? unavailableColor : fill} stroke="#fff" strokeWidth="1.5" fillRule="evenodd" />
      {crossed && <path d={path} fill="url(#attack-hatch-preview)" stroke="#263b50" strokeWidth="1.5" fillRule="evenodd" />}
      {noData && <path d={path} fill="url(#no-data-hatch-preview)" stroke="#263b50" strokeWidth="1.5" fillRule="evenodd" />}
    </svg>
  )
}

export default function RussiaMap({ predictions, threshold, noAlertRegions }: {
  predictions: Prediction[]
  threshold: number
  noAlertRegions: Set<string>
}) {
  const [regions, setRegions] = useState<Region[]>([])
  const [databaseRegions, setDatabaseRegions] = useState<Set<string>>(new Set())
  const [selected, setSelected] = useState<Region | null>(null)
  const [query, setQuery] = useState('')
  const [loadError, setLoadError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    fetch(geoUrl, { signal: controller.signal }).then(r => {
      if (!r.ok) throw new Error('GeoJSON unavailable')
      return r.json()
    }).then(data => setRegions(data.features ?? [])).catch(error => {
      if (error.name !== 'AbortError') setLoadError(true)
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/v1/regions', { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('Regions unavailable')
        return response.json() as Promise<string[]>
      })
      .then(names => setDatabaseRegions(new Set(names.map(normalizeRegionName))))
      .catch(error => {
        if (error.name !== 'AbortError') setDatabaseRegions(new Set())
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!selected) return
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') setSelected(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selected])

  const results = useMemo(() => query.trim() ? regions.filter(r => (r.properties?.region ?? '').toLocaleLowerCase('ru').includes(query.trim().toLocaleLowerCase('ru'))).slice(0, 12) : [], [regions, query])
  const predictionsByRegion = useMemo(
    () => new Map(predictions.map(prediction => [normalizeRegionName(prediction.region), prediction])),
    [predictions],
  )
  const getPrediction = (regionName?: string) =>
    isExcludedRegion(regionName ?? '')
      || noAlertRegions.has(normalizeRegionName(regionName ?? ''))
      ? undefined
      : predictionsByRegion.get(normalizeRegionName(regionName ?? ''))
  const getColor = (regionName?: string) => {
    if (isTooManyAttacksRegion(regionName ?? '')) return tooManyAttacksColor
    const prediction = getPrediction(regionName)
    return prediction ? getHeatmapColor(prediction.probability) : unavailableColor
  }
  const selectedPrediction = selected
    ? getPrediction(selected.properties.region)
    : undefined
  const selectedIsTooManyAttacks = isTooManyAttacksRegion(selected?.properties.region ?? '')
  const isKnownDatabaseRegion = (regionName?: string) =>
    databaseRegions.has(normalizeRegionName(regionName ?? ''))
  const isNoAlertRegion = (regionName?: string) =>
    noAlertRegions.has(normalizeRegionName(regionName ?? ''))

  return <div className="russia-map">
    <div className="region-search">
      <label htmlFor="region-query">Поиск региона</label>
      <input id="region-query" type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="Например, Кировская область" autoComplete="off" />
      {query.trim() && <div className="region-search-results">
        {results.length ? results.map((region, index) => <button key={`${region.properties.region}-${index}`} type="button" onClick={() => { setSelected(region); setQuery('') }}>{region.properties.region}</button>) : <span>Регион не найден</span>}
      </div>}
    </div>
    {loadError && <p role="alert">Не удалось загрузить границы регионов.</p>}
    <ComposableMap projection="geoMercator" projectionConfig={{ rotate: [-100, 0, 0], center: [0, 62], scale: 280 }} width={1000} height={500} style={{ width: '100%', height: 'auto', backgroundColor: 'transparent' }}>
      <ZoomableGroup
        center={[100, 62]}
        zoom={1}
        minZoom={1}
        maxZoom={8}
        translateExtent={[[-250, -125], [1250, 625]]}
      >
        <Geographies geography={geoUrl}>
  {({ geographies }) => (
      <>
        <defs>
          <pattern id="attack-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
            <line x1="0" y1="0" x2="0" y2="5" stroke="#263b50" strokeWidth="1.5" />
          </pattern>
          <pattern id="no-data-hatch" width="5" height="5" patternUnits="userSpaceOnUse">
            <line x1="0" y1="2.5" x2="5" y2="2.5" stroke="#263b50" strokeWidth="1.5" />
          </pattern>
        </defs>
        {geographies.map(geo => {
          const name = String(geo.properties?.region ?? '')
          const fill = getColor(name)
          const prediction = getPrediction(name)
          const tooManyAttacks = isTooManyAttacksRegion(name)
          const crossed = !tooManyAttacks && Boolean(prediction && prediction.probability > threshold)
          const noData = !tooManyAttacks && (
            isExcludedRegion(name)
            || isNoForecastRegion(name)
            || isNoAlertRegion(name)
          )

          return (
            <Fragment key={geo.rsmKey}>
              <Geography
                geography={geo}
                className="region-geography"
                fill={noData ? unavailableColor : fill}
                stroke="#FFFFFF"
                strokeWidth={0.5}
                onClick={() => {
                  const region = regions.find(
                    r => r.properties?.region === name
                  )
                  if (region) setSelected(region)
                }}
              />
              {crossed && (
                <Geography
                  geography={geo}
                  fill="url(#attack-hatch)"
                  stroke="none"
                  pointerEvents="none"
                />
              )}
              {noData && (
                <Geography
                  geography={geo}
                  fill="url(#no-data-hatch)"
                  stroke="none"
                  pointerEvents="none"
                />
              )}
            </Fragment>
          )
        })}
      </>
  )}
</Geographies>
        <Geographies geography={mapOnlyRegionsGeoUrl}>
          {({ geographies }) => (
            <>
              <defs>
                <pattern id="map-only-region-hatch" width="5" height="5" patternUnits="userSpaceOnUse">
                  <line x1="0" y1="2.5" x2="5" y2="2.5" stroke="#263b50" strokeWidth="1.5" />
                </pattern>
              </defs>
              {geographies.map(geo => {
                const name = String(geo.properties?.name_ru ?? '')
                const tooManyAttacks = isTooManyAttacksRegion(name)

                return (
                  <Fragment key={`map-only-${geo.rsmKey}`}>
                    <Geography
                      geography={geo}
                      className="map-only-region-geography"
                      fill={tooManyAttacks ? tooManyAttacksColor : unavailableColor}
                      stroke="#FFFFFF"
                      strokeWidth={0.5}
                      onClick={() => {
                        const geometry = geo.geometry
                        if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon') return
                        setSelected({
                          type: 'Feature',
                          properties: { region: name },
                          geometry,
                        })
                      }}
                    />
                    {!tooManyAttacks && (
                      <Geography
                        geography={geo}
                        fill="url(#map-only-region-hatch)"
                        stroke="none"
                        pointerEvents="none"
                      />
                    )}
                  </Fragment>
                )
              })}
            </>
          )}
        </Geographies>
        <Marker coordinates={[100, 62]} pointerEvents="none">
          <g>
            <animateMotion
              dur="65s"
              repeatCount="indefinite"
              rotate="auto"
              path="M -38 0 A 38 18 0 1 1 38 0 A 38 18 0 1 1 -38 0"
            />
            <image
              href={satelliteAsset}
              x={-56}
              y={-35}
              width={112}
              height={70}
              style={{ transform: 'rotate(-30deg)', transformOrigin: 'center' }}
            />
          </g>
        </Marker>
      </ZoomableGroup>
    </ComposableMap>
    <div className="attack-map-legend" role="img" aria-label="Условные обозначения карты">
      <div className="attack-map-legend-item">
        <svg className="attack-map-legend-swatch" viewBox="0 0 34 34" aria-hidden="true">
          <rect width="34" height="34" fill={tooManyAttacksColor} stroke="#263b50" strokeWidth="1" />
        </svg>
        <span>
          Черный цвет
          <strong>Слишком много атак</strong>
        </span>
      </div>
      <div className="attack-map-legend-item">
        <svg className="attack-map-legend-swatch" viewBox="0 0 34 34" aria-hidden="true">
          <defs>
            <pattern id="attack-hatch-legend" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
              <line x1="0" y1="0" x2="0" y2="5" stroke="#263b50" strokeWidth="1.5" />
            </pattern>
          </defs>
          <rect width="34" height="34" fill="#f8f6ee" stroke="#263b50" strokeWidth="1" />
          <rect width="34" height="34" fill="url(#attack-hatch-legend)" />
        </svg>
        <span>
          Диагональная штриховка
          <strong>Вероятность атаки выше порога ({(threshold * 100).toFixed(1)}%)</strong>
        </span>
      </div>
      <div className="attack-map-legend-item">
        <svg className="attack-map-legend-swatch" viewBox="0 0 34 34" aria-hidden="true">
          <defs>
            <pattern id="no-data-hatch-legend" width="5" height="5" patternUnits="userSpaceOnUse">
              <line x1="0" y1="2.5" x2="5" y2="2.5" stroke="#263b50" strokeWidth="1.5" />
            </pattern>
          </defs>
          <rect width="34" height="34" fill="#D8D8D2" stroke="#263b50" strokeWidth="1" />
          <rect width="34" height="34" fill="url(#no-data-hatch-legend)" />
        </svg>
        <span>
          Горизонтальная штриховка
          <strong>В истории не было атак</strong>
        </span>
      </div>
    </div>
    <p className="map-boundary-attribution">
      Дополнительные границы: <a href="https://www.geoboundaries.org/" target="_blank" rel="noreferrer">geoBoundaries</a> / OpenStreetMap · ODbL 1.0
    </p>
    {selected && <div className="region-modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) setSelected(null) }}>
      <section className="region-modal" role="dialog" aria-modal="true" aria-labelledby="region-modal-title">
        <div className="region-modal-header"><div><span className="region-modal-kicker">ВЫБРАННЫЙ РЕГИОН</span><h2 id="region-modal-title">{selected.properties.region}</h2></div><button type="button" className="region-modal-close" aria-label="Закрыть" onClick={() => setSelected(null)}>×</button></div>
        <div className="region-preview-container">
          <RegionShape
            feature={selected}
            fill={getColor(selected.properties.region)}
            crossed={!selectedIsTooManyAttacks && Boolean(selectedPrediction && selectedPrediction.probability > threshold)}
            noData={!selectedIsTooManyAttacks && (
              isExcludedRegion(selected.properties.region ?? '')
              || isNoAlertRegion(selected.properties.region ?? '')
              || (isNoForecastRegion(selected.properties.region ?? '')
                && !selectedPrediction)
              || (isKnownDatabaseRegion(selected.properties.region ?? '')
                && !selectedPrediction)
            )}
          />
        </div>
        {selectedPrediction ? (
          <p className="region-modal-note">
            Вероятность: {(selectedPrediction.probability * 100).toFixed(1)}%
          </p>
        ) : isNoAlertRegion(selected.properties.region ?? '') ? (
          <p className="region-modal-note">
            В истории региона не было атак, поэтому вероятность не отображается.
          </p>
        ) : (
          <p className="region-modal-note">Для этого региона нет данных в последнем прогнозе.</p>
        )}
      </section>
    </div>}
  </div>
}
