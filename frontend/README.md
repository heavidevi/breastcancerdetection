# React frontend

This Vite + React app uses the existing FastAPI service. It does not replace or duplicate the model API.

## Development

Start FastAPI in one terminal from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --port 8000
```

Then start the frontend in another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>. Vite forwards `/api/*` requests to FastAPI at `127.0.0.1:8000`.

## Production build

```powershell
cd frontend
npm run build
```

The build is written to `frontend/dist`. FastAPI serves that React build at `/` when it exists; before a build, it serves the original demo in `static/index.html`.

## Main files

- `src/App.jsx` — page layout, forms, state, and API requests.
- `src/styles.css` — visual design and responsive layout.
- `vite.config.js` — local dev server and API proxy.
