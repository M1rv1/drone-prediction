
import { useEffect, useState } from 'react'
import RussiaMap from './components/RussiaMap'
import { getHeatmapColor } from './heatmap'
import { normalizeRegionName } from './regionNames'
import vkIcon from './assets/vk.png'
import './App.css'

const emptyRegionSet = new Set<string>()

type Prediction = {
  region: string
  probability: number
}

type PredictionsResponse = {
  model_version: string
  forecast_for: string
  threshold: number
  predictions: Prediction[]
}

export default function App() {
  const [apiStatus, setApiStatus] = useState<
    'loading' | 'connected' | 'offline'
  >('loading')
  const [predictions, setPredictions] = useState<Prediction[]>([])
  const [noAlertRegions, setNoAlertRegions] = useState<Set<string> | null>(null)
  const [forecastFor, setForecastFor] = useState<Date | null>(null)
  const [modelVersion, setModelVersion] = useState('')
  const [threshold, setThreshold] = useState(0.5)
  const [apiError, setApiError] = useState('')

  useEffect(() => {
    let active = true

    const loadPredictions = async () => {
      try {
        const response = await fetch('/api/v1/predictions')
        const data = await response.json() as PredictionsResponse & {
          detail?: string
        }
        if (!response.ok) {
          throw new Error(data.detail ?? `HTTP ${response.status}`)
        }
        if (!active) return
        setPredictions(data.predictions)
        setForecastFor(new Date(data.forecast_for))
        setModelVersion(data.model_version)
        setThreshold(data.threshold)
        setApiError('')
        setApiStatus('connected')
      } catch (error) {
        if (!active) return
        setApiError(error instanceof Error ? error.message : 'Неизвестная ошибка')
        setApiStatus('offline')
      }
    }

    void loadPredictions()
    const interval = window.setInterval(() => void loadPredictions(), 60_000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/v1/regions/no-alerts', { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('No-alert regions unavailable')
        return response.json() as Promise<string[]>
      })
      .then(names => setNoAlertRegions(new Set(names.map(normalizeRegionName))))
      .catch(error => {
        if (error.name !== 'AbortError') setNoAlertRegions(new Set())
      })
    return () => controller.abort()
  }, [])

  const sortedPredictions = noAlertRegions
    ? predictions
        .filter(prediction => !noAlertRegions.has(normalizeRegionName(prediction.region)))
        .sort((first, second) => second.probability - first.probability)
    : []

  return (
    <main className="app">

      <header className="header">
        <a className="brand" href="#top">
          drone-prediction<span>✳</span>
        </a>

        <nav>
          <a href="#atlas">атлас</a>
          <a href="#how-it-works">как это работает</a>
          <a href="#about">о проекте</a>
          <a href="#project-repository">исходный код</a>
          <a href="#authors">авторы</a>
        </nav>

        <span className={`header-status api-status ${apiStatus}`}>
          <span className="api-dot" />
          {apiStatus === 'loading'
            ? 'CONNECTING...'
            : apiStatus === 'connected'
              ? 'API ПОДКЛЮЧЕНО'
              : 'API НЕДОСТУПНО'}
        </span>
      </header>

      <section className="hero" id="top">
        <div className="orbit" aria-hidden="true">
          <span>✦</span>
        </div>

        <div className="hero-grid" aria-hidden="true" />

        <div className="hero-copy">
          <span className="eyebrow">
            ИНТЕРАКТИВНЫЙ ЦИФРОВОЙ АТЛАС / 01
          </span>

          <h1>
            drone<span className="hero-title-dash">-</span><br />
            <strong>predic<span>t</span>ion.</strong>
          </h1>

          <p>
            Вероятностный прогноз атак дронов по регионам России
            на основе <strong>градиентного бустинга</strong>.
          </p>

          <a className="hero-button" href="#atlas">
            открыть атлас ↘
          </a>
        </div>

        <span className="hero-side">
          VISUAL STUDY — 2026
        </span>

        <span className="hero-bottom">
          ✳ &nbsp; ДЕКОРАТИВНАЯ АНИМАЦИЯ
        </span>
      </section>

      <section className="content" id="atlas">
        <div className="intro">
          <span className="eyebrow">
            01 / ИНТЕРАКТИВНАЯ ВИЗУАЛИЗАЦИЯ
          </span>

          <h2>атлас регионов<span>✳</span></h2>

          <p>
            Выберите регион, чтобы рассмотреть
            его географический контур.
          </p>
        </div>

        <div className="demo-notice">
          {forecastFor
            ? `Прогноз на ${forecastFor.toLocaleString('ru-RU', { timeZone: 'Europe/Moscow' })} МСК · модель ${modelVersion}`
            : 'Загружаем последний доступный прогноз…'}
        </div>

        <div className="map-container">
          <RussiaMap
            predictions={predictions}
            threshold={threshold}
            noAlertRegions={noAlertRegions ?? emptyRegionSet}
          />
        </div>

        <div className="heatmap-legend" aria-label="Шкала вероятности">
          <span>0%</span>
          <div
            className="heatmap-gradient"
            role="img"
            aria-label="Непрерывная шкала вероятности от низкой к высокой"
          />
          <span>100%</span>
        </div>

        <div className="forecast-panel">
          <span className="eyebrow">
            MODEL FORECAST
          </span>

          <h3>Вероятность по регионам</h3>

          {apiError && (
            <p className="api-error" role="alert">
              Не удалось обновить прогноз: {apiError}
            </p>
          )}

          {sortedPredictions.length ? (
            <div className="prediction-grid">
              {sortedPredictions.map(prediction => (
                <article className="prediction-card" key={prediction.region}>
                  <div className="prediction-card-heading">
                    <span>{prediction.region}</span>
                    <strong>{(prediction.probability * 100).toFixed(1)}%</strong>
                  </div>
                <div className="demo-data-track">
                  <div
                    className="demo-data-fill"
                    style={{
                      width: `${prediction.probability * 100}%`,
                      backgroundColor: getHeatmapColor(prediction.probability),
                    }}
                  />
                </div>
                </article>
              ))}
            </div>
          ) : !apiError && (
            <p>
              {noAlertRegions === null || predictions.length === 0
                ? 'Ожидаем данные прогноза от API…'
                : 'Для регионов без исторических атак вероятность не отображается.'}
            </p>
          )}

          <p>Вероятность события в ближайшие 24 часа по прогнозу модели.</p>
        </div>
      </section>

      <section className="how-section" id="how-it-works">
        <span className="eyebrow">
          02 / HOW IT WORKS
        </span>

        <h2>как это<br /><em>работает.</em> ✳</h2>

        <p className="how-description">
          От исходных данных до интерактивной визуализации.
        </p>

        <div className="how-grid">

          <article className="how-card">
            <span className="how-number">01</span>
            <h3>Данные</h3>
            <p>
              Подготовка и структурирование информации
              для последующего анализа.
            </p>
          </article>

          <article className="how-card">
            <span className="how-number">02</span>
            <h3>Машинное обучение</h3>
            <p>
              Исследование закономерностей с помощью
              методов машинного обучения.
            </p>
          </article>

          <article className="how-card">
            <span className="how-number">03</span>
            <h3>API</h3>
            <p>
              Передача структурированных данных
              между сервером и интерфейсом.
            </p>
          </article>

          <article className="how-card">
            <span className="how-number">04</span>
            <h3>Визуализация</h3>
            <p>
              Представление данных прогноза
              в интерактивном цифровом атласе.
            </p>
          </article>

        </div>
      </section>

      <section className="about" id="about">
        <span className="eyebrow">
          03 / О ПРОЕКТЕ
        </span>

        <h2>
          данные.<br />
          <em>география.</em> ✳
        </h2>

        <p className="about-description">
          drone-prediction — open-source командный исследовательский проект в области машинного обучения, анализа данных и географической визуализации в рамках образовательной программы ГУАП «Прикладной искусственный интеллект и наука о данных».
        </p>

        <p>
          Цифровой атлас вероятностных прогнозов.
          Не является системой официального оповещения. 
        </p>
        <p>
          На надежность прогноза могут сильно влиять <a href="https://habr.com/ru/companies/kozhindev/articles/953158/">дисбаланс атак</a> между регионами и ограниченный набор признаков.
        </p> 
      </section>

      <section className="project-repository" id="project-repository" aria-label="Репозиторий проекта">
        <div className="project-repository-copy">
          <span className="eyebrow">04 / OPEN-SOURCE PROJECT</span>
          <h2>исходный код проекта</h2>
          <p className="project-repository-description">
            C более подробным описанием программы можно ознакомиться в README.md
          </p>
        </div>
        <a
          href="https://github.com/M1rv1/drone-prediction"
          className="project-repository-link"
          aria-label="Открыть репозиторий проекта на GitHub"
          target="_blank"
          rel="noreferrer"
        >
          <span className="project-repository-label">
            GitHub проекта
            <small>ОТКРЫТЬ РЕПОЗИТОРИЙ</small>
          </span>
          <span className="project-repository-arrow" aria-hidden="true">↗</span>
        </a>
      </section>

      <section className="authors" id="authors">
        <span className="eyebrow">
            05 / PROJECT TEAM
        </span>

  <h2>авторы<span>✳</span></h2>

  <p className="authors-intro">
    Команда проекта drone-prediction.
  </p>

  <div className="team-grid">
    <div className="team-card">
      <div className="team-card-top">
        <span>01 / TEAM MEMBER</span>
        <span className="team-leader">TEAM LEADER</span>
      </div>
      <div className="team-card-content">
        <h3>Васильев Михаил</h3>
        <div className="team-socials" aria-label="Социальные сети Васильева Михаила">
          <a href="https://t.me/Mirvi2008" className="team-social-link team-social-tg" aria-label="Telegram Васильева Михаила" target="_blank" rel="noreferrer">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.8 4.2 18.6 19c-.24 1.07-1.03 1.33-2.08.83l-5.52-4.07-2.66 2.56c-.3.3-.54.54-1.1.54l.39-5.6 10.18-9.2c.44-.39-.1-.61-.68-.22L4.8 11.6l-5.44-1.7c-1.18-.37-1.2-1.18.25-1.75L20.25.9c.98-.36 1.84.24 1.55 3.3Z" /></svg>
          </a>
          <a href="https://vk.ru/id616562333" className="team-social-link team-social-vk" aria-label="VK Васильева Михаила" target="_blank" rel="noreferrer">
            <img src={vkIcon} alt="" className="team-vk-icon" />
          </a>
        </div>
      </div>
    </div>

    <div className="team-card">
      <div className="team-card-top">
        <span>02 / TEAM MEMBER</span>
        <div className="team-role-list">
          <span className="team-leader">FRONTEND</span>
          <span className="team-leader">ML SOLUTION</span>
        </div>
      </div>
      <div className="team-card-content">
        <h3>Блюм Таисия</h3>
        <div className="team-socials" aria-label="Социальные сети Блюм Таисии">
          <a href="https://t.me/fakemydeath" className="team-social-link team-social-tg" aria-label="Telegram Блюм Таисии" target="_blank" rel="noreferrer">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.8 4.2 18.6 19c-.24 1.07-1.03 1.33-2.08.83l-5.52-4.07-2.66 2.56c-.3.3-.54.54-1.1.54l.39-5.6 10.18-9.2c.44-.39-.1-.61-.68-.22L4.8 11.6l-5.44-1.7c-1.18-.37-1.2-1.18.25-1.75L20.25.9c.98-.36 1.84.24 1.55 3.3Z" /></svg>
          </a>
          <a href="https://vk.ru/idfakemydeath" className="team-social-link team-social-vk" aria-label="VK Блюм Таисии" target="_blank" rel="noreferrer">
            <img src={vkIcon} alt="" className="team-vk-icon" />
          </a>
        </div>
      </div>
    </div>

    <div className="team-card">
      <div className="team-card-top">
        <span>03 / TEAM MEMBER</span>
        <span className="team-leader">ML SOLUTION</span>
      </div>
      <div className="team-card-content">
        <h3>Попов Егор</h3>
        <div className="team-socials" aria-label="Социальные сети Попова Егора">
          <a href="https://t.me/Bobovuy" className="team-social-link team-social-tg" aria-label="Telegram Попова Егора" target="_blank" rel="noreferrer">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.8 4.2 18.6 19c-.24 1.07-1.03 1.33-2.08.83l-5.52-4.07-2.66 2.56c-.3.3-.54.54-1.1.54l.39-5.6 10.18-9.2c.44-.39-.1-.61-.68-.22L4.8 11.6l-5.44-1.7c-1.18-.37-1.2-1.18.25-1.75L20.25.9c.98-.36 1.84.24 1.55 3.3Z" /></svg>
          </a>
          <a href="https://vk.ru/valinok1" className="team-social-link team-social-vk" aria-label="VK Попова Егора" target="_blank" rel="noreferrer">
            <img src={vkIcon} alt="" className="team-vk-icon" />
          </a>
        </div>
      </div>
    </div>

    <div className="team-card">
      <div className="team-card-top">
        <span>04 / TEAM MEMBER</span>
        <span className="team-leader">BACKEND</span>
      </div>
      <div className="team-card-content">
        <h3>Гончаров Андрей</h3>
        <div className="team-socials" aria-label="Социальные сети Гончарова Андрея">
          <a href="https://t.me/ztxfuture" className="team-social-link team-social-tg" aria-label="Telegram Гончарова Андрея" target="_blank" rel="noreferrer">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.8 4.2 18.6 19c-.24 1.07-1.03 1.33-2.08.83l-5.52-4.07-2.66 2.56c-.3.3-.54.54-1.1.54l.39-5.6 10.18-9.2c.44-.39-.1-.61-.68-.22L4.8 11.6l-5.44-1.7c-1.18-.37-1.2-1.18.25-1.75L20.25.9c.98-.36 1.84.24 1.55 3.3Z" /></svg>
          </a>
          <a href="https://vk.ru/ztrxxxx" className="team-social-link team-social-vk" aria-label="VK Гончарова Андрея" target="_blank" rel="noreferrer">
            <img src={vkIcon} alt="" className="team-vk-icon" />  
          </a>
        </div>
      </div>
    </div>
  </div>
</section>
      <footer className="footer">
  <svg
    className="footer-word"
    viewBox="0 0 1000 100"
    preserveAspectRatio="none"
    role="img"
    aria-label="ГУАП2026"
  >
    <defs>
      <linearGradient
        id="footer-word-gradient"
        x1="0"
        y1="0"
        x2="1"
        y2="0"
        spreadMethod="reflect"
      >
        <stop offset="0%" stopColor="#6d64ff" />
        <stop offset="25%" stopColor="#b35cff" />
        <stop offset="50%" stopColor="#ff6ebc" />
        <stop offset="75%" stopColor="#6ee7ff" />
        <stop offset="100%" stopColor="#8b70ff" />
        <animateTransform
          attributeName="gradientTransform"
          type="translate"
          values="-1 0;1 0;-1 0"
          dur="26s"
          repeatCount="indefinite"
        />
      </linearGradient>
    </defs>
    <text
      x="0"
      y="82"
      textLength="1000"
      lengthAdjust="spacingAndGlyphs"
      fill="url(#footer-word-gradient)"
    >
      ГУАП2026
    </text>
  </svg>
      </footer>
    </main>
  )
}
