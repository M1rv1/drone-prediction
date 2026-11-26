const predictionsElement = document.querySelector("#predictions");
const forecastTimeElement = document.querySelector("#forecast-time");
const modelVersionElement = document.querySelector("#model-version");
const refreshButton = document.querySelector("#refresh");

const riskLabels = {
  low: "Низкий риск",
  medium: "Средний риск",
  high: "Высокий риск",
};

function showMessage(message, isError = false) {
  predictionsElement.replaceChildren();

  const element = document.createElement("p");
  element.className = isError ? "message message-error" : "message";
  element.textContent = message;
  predictionsElement.append(element);
}

function renderPredictions(data) {
  predictionsElement.replaceChildren();

  for (const prediction of data.predictions) {
    const card = document.createElement("article");
    card.className = "prediction";

    const region = document.createElement("div");
    region.className = "region";
    region.textContent = prediction.region;

    const probability = document.createElement("div");
    probability.className = "probability";
    probability.textContent = `${(prediction.probability * 100).toFixed(1)}%`;

    const risk = document.createElement("span");
    risk.className = `risk risk-${prediction.risk_level}`;
    risk.textContent = riskLabels[prediction.risk_level] ?? prediction.risk_level;

    card.append(region, probability, risk);
    predictionsElement.append(card);
  }

  const forecastDate = new Date(data.forecast_for);
  forecastTimeElement.textContent = `Прогноз на ${forecastDate.toLocaleString("ru-RU", {
    timeZone: "Europe/Moscow",
  })} МСК`;
  modelVersionElement.textContent = `Модель: ${data.model_version}`;
}

async function loadPredictions() {
  refreshButton.disabled = true;

  try {
    const response = await fetch("/api/v1/predictions", {
      headers: { Accept: "application/json" },
    });

    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const detail = body?.detail ?? `HTTP ${response.status}`;
      throw new Error(detail);
    }

    renderPredictions(await response.json());
  } catch (error) {
    forecastTimeElement.textContent = "Не удалось получить прогноз";
    modelVersionElement.textContent = "";
    showMessage(`Ошибка загрузки: ${error.message}`, true);
  } finally {
    refreshButton.disabled = false;
  }
}

refreshButton.addEventListener("click", loadPredictions);
loadPredictions();
window.setInterval(loadPredictions, 60_000);
