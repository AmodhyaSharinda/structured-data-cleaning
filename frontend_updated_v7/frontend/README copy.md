# Structured Data Cleaning — React Frontend

A production-grade data cleaning UI wired to your FastAPI backend (`main.py`).

## Quick Start

```bash
# 1. Install dependencies
npm install

# 2. Copy env file and adjust if needed
cp .env.example .env

# 3. Start FastAPI backend (in a separate terminal)
uvicorn main:app --reload

# 4. Start the frontend (dev server proxies API calls to :8000)
npm run dev
```

Open http://localhost:5173

---

## API Contract

The frontend talks to these FastAPI routes from your `main.py`:

### `POST /upload`
**Request:** `multipart/form-data` with field `file` (CSV / XLSX / XLS)  
**Response:**
```json
{
  "dataset_id": "abc123",
  "rows": [{ "id": 1, "name": "Alice", ... }]  // optional preview
}
```

---

### `POST /rules`
**Request:** `multipart/form-data` with field `file` (PDF / CSV / TXT)  
**Response:** `{ "status": "ok" }`

---

### `POST /processing`
**Request:** `{ "dataset_id": "abc123" }`  
**Response:**
```json
{
  "quality_score": 64,
  "issues": [
    {
      "row": 1,
      "column": "age",
      "issueType": "missing",       // "missing" | "outlier" | "invalid"
      "currentValue": null,
      "mlSuggestion": 31,
      "alternatives": [29, 34],
      "capSuggestion": null,
      "xaiExplanation": "Median age for Engineering dept is 31..."
    }
  ]
}
```

---

### `POST /fixes`
**Request:**
```json
{
  "dataset_id": "abc123",
  "selections": [
    { "row": 1, "column": "age", "value": 31 },
    { "row": 4, "column": "age", "value": "DELETE" }
  ]
}
```
**Response:**
```json
{
  "quality_score": 87,
  "rows": [{ "id": 1, "name": "Alice", "age": 31, ... }]
}
```

---

### `POST /kafka`
**Request:** `{ "dataset_id": "abc123" }`  
**Response:** `{ "status": "streaming", "topic": "..." }`

---

## Offline / Demo Mode

If the backend is unavailable, the app automatically falls back to built-in demo data so the full UI flow remains testable without a running server.

## Build for Production

```bash
npm run build
# Output: dist/
```
