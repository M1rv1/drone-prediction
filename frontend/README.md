# Frontend

The React/Vite application displays regional forecasts from the backend API.

## Local development

Install dependencies and run the frontend:

```powershell
npm ci
npm run dev
```

Vite proxies `/api` requests to `http://127.0.0.1:8000`; start the backend separately.

## Production

Create a static build with `npm run build`. The Docker image builds the app with Node
and serves the generated files through nginx. Nginx proxies `/api/` to the
`drone-api` service.
